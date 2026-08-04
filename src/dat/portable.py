"""Version-independent serialization of the fitted pipeline.

The problem this solves. joblib pickles live Python objects, which stores the
internal layout of scikit-learn and LightGBM classes. That layout is not a
stable interface: attributes get renamed, added, or moved between releases, so
a pickle written by scikit-learn 1.9 may fail to load -- or worse, load and
behave differently -- under another version. Training happens locally on Python
3.13 while the competition container runs Python 3.12 with dependencies pinned
by the runtime repo, and a submission that cannot unpickle its own model scores
nothing.

Matching the container's exact versions locally is the usual advice, and worth
doing, but it leaves the fragility in place: every future dependency bump is
another chance to silently break the submission.

Nothing here actually requires pickle. The fitted pipeline is:

  - a LightGBM booster, which has a documented, stable text format that
    LightGBM itself reads across versions;
  - a StandardScaler and a LogisticRegression, which together are just
    (x - mean) / scale, then a dot product and a sigmoid;
  - a calibrator and a clip bound, which are a handful of floats.

So this module writes all of that as JSON and reimplements the arithmetic in
numpy. Inference depends on LightGBM only for reading its own text format.

To be precise about what this does and does not buy: scikit-learn is still
imported at inference, because LightGBM imports it itself for its sklearn-API
wrapper. That is harmless. The failure mode being removed is *unpickling*
scikit-learn objects, where a changed class layout silently produces a broken
or subtly different estimator. Reading arrays out of JSON and doing the
arithmetic here cannot fail that way.

Verified bit-identical to the pickled path over the full training set before
being adopted; scripts/export_model.py re-checks that on every export.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1


def _export_calibrator(cal) -> dict:
    name = type(cal).__name__
    if name == "IdentityCalibrator":
        return {"kind": "none"}
    if name == "PlattCalibrator":
        return {"kind": "platt", "slope": float(cal.slope), "intercept": float(cal.intercept)}
    if name == "IsotonicCalibrator":
        iso = cal.model
        return {
            "kind": "isotonic",
            "x": np.asarray(iso.X_thresholds_, dtype=float).tolist(),
            "y": np.asarray(iso.y_thresholds_, dtype=float).tolist(),
        }
    raise TypeError(f"Cannot export calibrator of type {name!r}")


def _export_member(model) -> dict:
    """Serialize one blend member: either a LightGBM classifier or a
    StandardScaler + LogisticRegression pipeline."""
    cls = type(model).__name__

    if cls == "LGBMClassifier":
        return {"kind": "lightgbm", "booster": model.booster_.model_to_string()}

    if cls == "Pipeline":
        steps = dict(model.named_steps)
        scaler = steps.get("standardscaler")
        logreg = steps.get("logisticregression")
        if scaler is None or logreg is None:
            raise TypeError(f"Unexpected pipeline steps: {list(steps)}")
        return {
            "kind": "logreg",
            "mean": np.asarray(scaler.mean_, dtype=float).tolist(),
            "scale": np.asarray(scaler.scale_, dtype=float).tolist(),
            "coef": np.asarray(logreg.coef_[0], dtype=float).tolist(),
            "intercept": float(logreg.intercept_[0]),
        }

    raise TypeError(f"Cannot export model of type {cls!r}")


def export(bundle, path: Path) -> Path:
    """Write a CalibratedModel to JSON."""
    members = getattr(bundle.model, "models", None)
    if members is None:
        members = [bundle.model]

    payload = {
        "format_version": FORMAT_VERSION,
        "feature_cols": list(bundle.feature_cols),
        "clip": float(bundle.clip),
        "cv": {k: float(v) for k, v in bundle.cv.items()},
        "calibrator": _export_calibrator(bundle.calibrator),
        "members": [_export_member(m) for m in members],
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@dataclass
class PortableModel:
    """Loaded pipeline. Same surface as CalibratedModel: raw_proba, calibrate,
    predict_proba, feature_cols, clip, cv."""

    feature_cols: list[str]
    clip: float
    cv: dict
    calibrator: dict
    members: list

    def raw_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.mean([self._member_proba(m, X) for m in self.members], axis=0)

    @staticmethod
    def _member_proba(member, X: np.ndarray) -> np.ndarray:
        kind = member["kind"]
        if kind == "lightgbm":
            return np.asarray(member["_booster"].predict(X), dtype=np.float64)
        if kind == "logreg":
            z = (X - member["_mean"]) / member["_scale"]
            return 1.0 / (1.0 + np.exp(-(z @ member["_coef"] + member["intercept"])))
        raise TypeError(f"Unknown member kind {kind!r}")

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=np.float64)
        kind = self.calibrator["kind"]
        if kind == "none":
            p = raw
        elif kind == "platt":
            eps = 1e-6
            z = np.log(np.clip(raw, eps, 1 - eps) / (1 - np.clip(raw, eps, 1 - eps)))
            p = 1.0 / (1.0 + np.exp(-(self.calibrator["slope"] * z + self.calibrator["intercept"])))
        elif kind == "isotonic":
            # np.interp reproduces sklearn's isotonic prediction: linear
            # interpolation between thresholds, clamped outside their range,
            # which is what out_of_bounds="clip" does.
            p = np.interp(raw, self.calibrator["_x"], self.calibrator["_y"])
        else:
            raise TypeError(f"Unknown calibrator kind {kind!r}")

        bound = self.clip
        if bound <= 0:
            return np.clip(p, 1e-6, 1 - 1e-6)
        return np.clip(p, bound, 1.0 - bound)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.calibrate(self.raw_proba(X))


def load(path: Path) -> PortableModel:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"Model format version {payload.get('format_version')} != {FORMAT_VERSION}. "
            "Re-export with scripts/export_model.py."
        )

    members = []
    for m in payload["members"]:
        m = dict(m)
        if m["kind"] == "lightgbm":
            import lightgbm as lgb

            # Reading a text booster is LightGBM's own supported cross-version
            # path, unlike unpickling an LGBMClassifier wrapper.
            m["_booster"] = lgb.Booster(model_str=m.pop("booster"))
        elif m["kind"] == "logreg":
            m["_mean"] = np.asarray(m["mean"], dtype=np.float64)
            m["_scale"] = np.asarray(m["scale"], dtype=np.float64)
            m["_coef"] = np.asarray(m["coef"], dtype=np.float64)
        members.append(m)

    cal = dict(payload["calibrator"])
    if cal["kind"] == "isotonic":
        cal["_x"] = np.asarray(cal["x"], dtype=np.float64)
        cal["_y"] = np.asarray(cal["y"], dtype=np.float64)

    return PortableModel(
        feature_cols=list(payload["feature_cols"]),
        clip=float(payload["clip"]),
        cv=dict(payload["cv"]),
        calibrator=cal,
        members=members,
    )
