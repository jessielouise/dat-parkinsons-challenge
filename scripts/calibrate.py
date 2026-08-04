"""Choose the calibration method and clip bound under nested grouped CV.

Why nested. Calibrating on out-of-fold predictions and then scoring those same
predictions overstates the gain: the calibrator saw every row it is being
judged on. The honest version holds out a set of centers (outer fold), runs a
second grouped split inside the remaining data to produce out-of-fold scores,
fits the calibrator and picks the clip bound from those, and only then touches
the held-out centers. That is also exactly what happens at submission time --
calibrator fit on training data, applied to scans from centers it has never
seen -- so the number this prints is the number to believe.

Usage:
    python scripts/calibrate.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dat.calibration import (  # noqa: E402
    CALIBRATORS,
    apply_clip,
    best_clip,
    oof_scores,
)
from dat.validation import grouped_folds, infer_center, report  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))

# Extends well past where the optimum is expected. An uncalibrated model wants
# a heavy clip because clipping is the only correction available to it, so a
# grid that stops too early silently truncates that arm and flatters it in the
# comparison. If a chosen bound lands on the last entry, widen this.
CLIP_GRID = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30)

# Note on variance: there is no seed to average over here. With 7 inferred
# centers going into 5 grouped folds the partition is fully determined --
# StratifiedGroupKFold returns byte-identical folds for every random_state, as
# it must when there are barely more groups than folds. So the arms below are
# compared on one fixed split, and the uncertainty that matters is over scans
# rather than over splits. A paired bootstrap supplies it: resample scans,
# rescore both arms on the same resample, and look at the distribution of the
# difference. Paired, because the arms share a split and their errors are
# highly correlated -- comparing independent confidence intervals would hide a
# difference that is consistent scan by scan.
N_BOOTSTRAP = 2000


def make_lgbm():
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        verbose=-1,
    )


def make_logreg():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))


BASE_MODELS = {"lgbm": make_lgbm, "logreg": make_logreg}


def load() -> tuple[np.ndarray, np.ndarray, pd.Series, list[str]]:
    feats = pd.read_csv(DATA_DIR / "features.csv")
    labels = pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
    geometry = pd.read_csv(DATA_DIR / "geometry.csv")

    df = feats.merge(labels, on="uid").merge(geometry[["uid", "zoom_x"]], on="uid")
    df["center"] = infer_center(df)

    feature_cols = [c for c in feats.columns if c != "uid"]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    y = df["is_pathologic"].to_numpy()
    return X, y, df["center"], feature_cols


def nested_oof(
    X: np.ndarray,
    y: np.ndarray,
    groups: pd.Series,
    method: str,
    blend: bool,
    n_splits: int = 5,
    inner_splits: int = 4,
    seed: int = 0,
) -> tuple[np.ndarray, list[float]]:
    """Outer out-of-fold predictions with calibration fit strictly inside.

    Returns the predictions and the clip bound chosen in each outer fold, so
    that the stability of that choice across folds is visible rather than
    assumed.
    """
    preds = np.zeros(len(y), dtype=np.float64)
    chosen_clips: list[float] = []

    for train_idx, val_idx in grouped_folds(pd.Series(y), groups, n_splits=n_splits, seed=seed):
        inner_groups = groups.iloc[train_idx].reset_index(drop=True)
        inner_y = y[train_idx]
        inner_folds = list(
            grouped_folds(pd.Series(inner_y), inner_groups, n_splits=inner_splits, seed=seed)
        )

        def score(make, Xtr, ytr, Xte):
            model = make()
            model.fit(Xtr, ytr)
            return model.predict_proba(Xte)[:, 1]

        names = ["lgbm", "logreg"] if blend else ["lgbm"]

        # Inner out-of-fold scores drive the calibrator; outer-val scores come
        # from models refit on the whole outer-train set.
        inner_oof = np.mean(
            [oof_scores(BASE_MODELS[n], X[train_idx], inner_y, inner_folds) for n in names], axis=0
        )
        outer_raw = np.mean(
            [score(BASE_MODELS[n], X[train_idx], y[train_idx], X[val_idx]) for n in names], axis=0
        )

        calibrator = CALIBRATORS[method].fit(inner_oof, inner_y)
        clip, _ = best_clip(inner_y, calibrator.predict(inner_oof), grid=CLIP_GRID)
        chosen_clips.append(clip)

        preds[val_idx] = apply_clip(calibrator.predict(outer_raw), clip)

    return preds, chosen_clips


def main() -> None:
    X, y, groups, feature_cols = load()
    print(f"{len(y)} scans, {len(feature_cols)} features, {y.mean():.1%} positive")
    print(f"{groups.nunique()} inferred centers\n")

    from sklearn.metrics import log_loss

    print(f"{'constant base rate':34s} log_loss={log_loss(y, np.full(len(y), y.mean())):.4f}")
    print()

    header = f"{'arm':34s} {'log_loss':>9s} {'auc':>7s} {'brier':>7s}   clips per fold"
    print(header)
    print("-" * len(header))

    preds_by_arm: dict[str, np.ndarray] = {}
    results: dict[str, dict[str, float]] = {}
    for blend in (False, True):
        for method in ("none", "platt", "isotonic"):
            name = ("blend" if blend else "lgbm") + f" + {method}"
            preds, clips = nested_oof(X, y, groups, method=method, blend=blend)
            scores = report(y, preds)
            preds_by_arm[name] = preds
            results[name] = scores
            print(
                f"{name:34s} {scores['log_loss']:9.4f} {scores['auc']:7.4f} "
                f"{scores['brier']:7.4f}   {','.join(f'{c:g}' for c in clips)}"
            )

    best_name = min(results, key=lambda k: results[k]["log_loss"])
    print(f"\nBest by log loss: {best_name}  ({results[best_name]['log_loss']:.4f})")

    # Paired bootstrap of the winner against every other arm.
    print(f"\nPaired bootstrap vs {best_name} ({N_BOOTSTRAP} resamples of scans):")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), size=(N_BOOTSTRAP, len(y)))
    best_preds = preds_by_arm[best_name]

    def boot_losses(p: np.ndarray) -> np.ndarray:
        per_scan = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        return per_scan[idx].mean(axis=1)

    best_boot = boot_losses(best_preds)
    for name, preds in preds_by_arm.items():
        if name == best_name:
            continue
        diff = boot_losses(preds) - best_boot  # positive => this arm is worse
        lo, hi = np.percentile(diff, [2.5, 97.5])
        verdict = "worse" if lo > 0 else ("better" if hi < 0 else "tie")
        print(f"  {name:34s} delta={diff.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  {verdict}")

    # Per-center breakdown of the winner. A mean can hide one center where the
    # calibration is inverted, which is the failure that would carry over to
    # the unseen test centers.
    print(f"\n{best_name} by center:")
    from sklearn.metrics import log_loss

    for center in sorted(groups.unique()):
        m = (groups == center).to_numpy()
        if len(np.unique(y[m])) < 2:
            continue
        print(
            f"  center {center:>5s}  n={m.sum():4d}  pos={y[m].mean():.2f}  "
            f"log_loss={log_loss(y[m], best_preds[m], labels=[0, 1]):.4f}"
        )


if __name__ == "__main__":
    main()
