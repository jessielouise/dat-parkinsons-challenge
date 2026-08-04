"""Cross-validation that respects the multicenter structure.

The single biggest way to fool yourself in this competition is random k-fold.
The data comes from ten hospitals with different scanners, reconstruction
settings, and patient populations. A model can learn "which hospital is this"
and ride the correlation between hospital and class balance to a great CV score
that collapses on the private leaderboard.

Validate by holding out whole centers. If grouped CV is much worse than random
CV, the gap is the amount of center leakage in your features, and closing it is
where the competition is won.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def infer_center(geometry: pd.DataFrame) -> pd.Series:
    """Recover an acquisition-center proxy from scanner geometry.

    The competition says the data spans ten hospitals but ships no center
    column, and grouped CV needs groups. Voxel spacing and matrix size are
    properties of the scanner and its reconstruction protocol rather than of
    the patient, so they act as a fingerprint: scans sharing an in-plane
    spacing almost certainly come from the same scanner model, and usually the
    same site.

    Rounding to 2dp on in-plane spacing gives a workable partition of the 1362
    training scans: six families cover ~93% of the data (2.46, 3.90, 2.30,
    2.40, 3.30, 1.47 mm), with a long tail of small groups. The tail is bucketed
    into a single "other" group, since dozens of singleton groups would make
    grouped CV degenerate.

    This is a proxy, not ground truth. It is deliberately conservative: if two
    sites share a scanner model they will be merged into one group, which makes
    the validation estimate pessimistic rather than optimistic. That is the
    right direction to err.
    """
    spacing = geometry["zoom_x"].round(2)
    counts = spacing.value_counts()
    major = counts[counts >= 20].index
    return spacing.where(spacing.isin(major), other=-1.0).astype(str)


def grouped_folds(
    labels: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    seed: int = 0,
):
    """Yield (train_idx, val_idx) keeping each center entirely on one side.

    Stratified on the label so every fold sees both classes, grouped on center
    so none is split. If you have fewer centers than n_splits, drop n_splits.
    """
    n_groups = groups.nunique()
    if n_groups < n_splits:
        raise ValueError(
            f"Only {n_groups} centers available, cannot make {n_splits} grouped folds."
        )
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from cv.split(np.zeros(len(labels)), labels, groups)


def leave_one_center_out(labels: pd.Series, groups: pd.Series):
    """Hold out one center at a time.

    The pessimistic estimate, and the closest analogue to being scored on data
    from a center you have never seen. Worth running once even though it is
    slower than k-fold.
    """
    for center in sorted(groups.unique()):
        val = np.flatnonzero((groups == center).to_numpy())
        train = np.flatnonzero((groups != center).to_numpy())
        yield center, train, val


def report(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Score a fold under several metrics.

    **log_loss is the leaderboard metric.** AUROC is displayed on the
    leaderboard for reference but does not affect standings or prizes. The
    others are kept because they diagnose different things: AUC isolates
    ranking quality (it is invariant to any monotone rescaling and so cannot
    see calibration at all), while Brier and log loss both punish
    miscalibration. A change that lifts AUC but raises log loss is a
    regression here, and watching them side by side is how you notice.
    """
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        log_loss,
        roc_auc_score,
    )

    return {
        "auc": roc_auc_score(y_true, y_prob),
        "average_precision": average_precision_score(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob, labels=[0, 1]),
        "brier": brier_score_loss(y_true, y_prob),
    }
