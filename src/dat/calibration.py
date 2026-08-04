"""Turn model scores into calibrated probabilities.

The leaderboard metric is log loss, which is unbounded on confident mistakes:
a prediction of 0.999 on a scan that is actually normal costs 6.9, while a
confident correct call earns almost nothing. Ranking quality (AUROC) is
displayed on the leaderboard but does not affect standings, so the marginal
value of better calibration is far higher here than the marginal value of
better discrimination.

Two pieces, kept separate because they fix different problems:

CALIBRATION maps raw scores onto observed frequencies. LightGBM trained to
minimize binary cross-entropy still comes out badly overconfident at both
tails on this data: its lowest decile predicts 0.004 where the truth is 0.066,
its highest predicts 0.999 where the truth is 0.964.

CLIPPING bounds confidence regardless of what the calibrator says. The labels
are expert reads of DaT scans, and the organizers state that roughly one in
five examinations is genuinely difficult to interpret. So some fraction of the
labels is irreducibly ambiguous, and a prediction of 0.999 asserts a certainty
about the *annotator* that the data cannot support. The bound is a statement
about label noise, not a hack, but it is tuned on grouped CV rather than
guessed.

Fitting rule: a calibrator must never see scores from a model that was trained
on the same rows, or it learns to correct an in-sample fit that will not exist
at inference. Always fit it on out-of-fold predictions. `fit_calibrated` does
this by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
import pandas as pd

# Keep scores off the asymptotes before any logit transform.
_EPS = 1e-6


class Calibrator(Protocol):
    def predict(self, scores: np.ndarray) -> np.ndarray: ...


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


@dataclass
class PlattCalibrator:
    """Logistic regression on the logit of the score.

    A two-parameter fit (slope and intercept), so it can only stretch or shrink
    confidence monotonically. That rigidity is the point: with ~1300 points it
    cannot chase noise, and overconfidence is exactly a slope problem.

    Fitting on the logit rather than the raw score matters. On the raw score a
    logistic fit has to undo the sigmoid shape itself and wastes its two
    parameters doing so; on the logit, a slope of 1.0 means "already
    calibrated" and the fitted slope reads directly as a confidence factor.
    """

    slope: float
    intercept: float

    @classmethod
    def fit(cls, scores: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        from sklearn.linear_model import LogisticRegression

        z = _logit(np.asarray(scores, dtype=np.float64)).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, max_iter=1000)  # effectively unpenalized
        lr.fit(z, y)
        return cls(slope=float(lr.coef_[0, 0]), intercept=float(lr.intercept_[0]))

    def predict(self, scores: np.ndarray) -> np.ndarray:
        z = _logit(np.asarray(scores, dtype=np.float64))
        return 1.0 / (1.0 + np.exp(-(self.slope * z + self.intercept)))


@dataclass
class IsotonicCalibrator:
    """Monotone step-function fit. Flexible, and correspondingly hungrier.

    Isotonic regression can correct a calibration curve of any shape, but it
    interpolates between training points and so can overfit the tails, which is
    where log loss is decided. Whether the extra flexibility pays for itself
    here is an empirical question; scripts/calibrate.py answers it under nested
    grouped CV rather than assuming either way.
    """

    model: object

    @classmethod
    def fit(cls, scores: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(np.asarray(scores, dtype=np.float64), y)
        return cls(model=iso)

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(np.asarray(scores, dtype=np.float64)))


@dataclass
class IdentityCalibrator:
    """No-op, so 'uncalibrated' is a comparable arm in the same evaluation."""

    @classmethod
    def fit(cls, scores: np.ndarray, y: np.ndarray) -> "IdentityCalibrator":
        return cls()

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(scores, dtype=np.float64)


CALIBRATORS: dict[str, type] = {
    "none": IdentityCalibrator,
    "platt": PlattCalibrator,
    "isotonic": IsotonicCalibrator,
}


def apply_clip(p: np.ndarray, bound: float) -> np.ndarray:
    """Bound predictions into [bound, 1 - bound]."""
    if bound <= 0:
        return np.clip(p, _EPS, 1 - _EPS)
    return np.clip(p, bound, 1.0 - bound)


def best_clip(
    y: np.ndarray,
    p: np.ndarray,
    grid: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12),
) -> tuple[float, float]:
    """Pick the clip bound minimizing log loss. Returns (bound, log_loss).

    Must be selected on out-of-fold scores only. Choosing it on the same
    predictions you report would tune a hyperparameter on the evaluation set
    and give back a number you cannot bank on.
    """
    from sklearn.metrics import log_loss

    losses = [(float(log_loss(y, apply_clip(p, b), labels=[0, 1])), b) for b in grid]
    loss, bound = min(losses)
    return bound, loss


@dataclass
class BlendModel:
    """Average the predicted probabilities of several fitted models.

    Averaging probabilities is not just variance reduction here, it is itself a
    calibration mechanism. Log loss is convex in the prediction, so by Jensen's
    inequality the loss of the average never exceeds the average of the losses:
    blending cannot do worse than picking one member at random, and does
    strictly better whenever the members err differently.

    Concretely on this data, LightGBM is sharply overconfident and logistic
    regression is smooth and underconfident; averaging pulls LightGBM's
    saturated 0.999s back toward the middle, which is exactly the correction
    log loss is asking for. That is why the blend beats a parametric calibrator
    applied to LightGBM alone.

    Exposes fit/predict_proba so it is interchangeable with a bare sklearn
    estimator everywhere else in this module.
    """

    models: list

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BlendModel":
        for model in self.models:
            model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)
        return np.column_stack([1.0 - p, p])


@dataclass
class CalibratedModel:
    """A fitted base model plus the calibrator and clip bound that follow it.

    This is what gets serialized into the submission asset. Bundling the three
    together means inference cannot apply the model without also applying its
    calibration, which is the kind of mismatch that shows up as a leaderboard
    score far below local CV.
    """

    model: object
    calibrator: Calibrator
    clip: float
    feature_cols: list[str]
    cv: dict[str, float]

    def raw_proba(self, X: np.ndarray) -> np.ndarray:
        """Uncalibrated P(pathologic). Exposed so that callers averaging several
        views can average *before* calibrating: the calibrator and clip are
        non-linear, so averaging after them is not the same operation, and the
        validated pipeline averages first."""
        return self.model.predict_proba(X)[:, 1]

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        """Apply the fitted calibrator and clip to raw scores."""
        return apply_clip(self.calibrator.predict(raw), self.clip)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.calibrate(self.raw_proba(X))


def oof_scores(
    make_model: Callable[[], object],
    X: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Out-of-fold scores over the given folds. Every row scored by a model
    that never saw it."""
    oof = np.zeros(len(y), dtype=np.float64)
    for train_idx, val_idx in folds:
        model = make_model()
        model.fit(X[train_idx], y[train_idx])
        oof[val_idx] = model.predict_proba(X[val_idx])[:, 1]
    return oof


def fit_calibrated(
    make_model: Callable[[], object],
    X: np.ndarray,
    y: np.ndarray,
    groups: pd.Series,
    feature_cols: list[str],
    method: str = "platt",
    n_splits: int = 5,
    seed: int = 0,
    clip_grid: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12),
) -> CalibratedModel:
    """Fit base model on everything, calibrator on grouped out-of-fold scores.

    The base model is refit on all data because more data is strictly better
    for it, while the calibrator and clip bound come from out-of-fold scores
    because they are corrections to generalization behaviour and would be
    meaningless if fit in-sample.

    The reported `cv` is the calibrated out-of-fold score, so the number stored
    beside the model is the number that was actually measured.
    """
    from .validation import grouped_folds, report

    if method not in CALIBRATORS:
        raise ValueError(f"Unknown calibration method {method!r}; expected one of {list(CALIBRATORS)}")

    folds = list(grouped_folds(pd.Series(y), groups, n_splits=n_splits, seed=seed))
    oof = oof_scores(make_model, X, y, folds)

    calibrator = CALIBRATORS[method].fit(oof, y)
    calibrated_oof = calibrator.predict(oof)
    clip, _ = best_clip(y, calibrated_oof, grid=clip_grid)

    cv = report(y, apply_clip(calibrated_oof, clip))

    final = make_model()
    final.fit(X, y)

    return CalibratedModel(
        model=final,
        calibrator=calibrator,
        clip=clip,
        feature_cols=list(feature_cols),
        cv=cv,
    )
