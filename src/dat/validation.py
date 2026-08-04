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

    The official metric is not yet confirmed, so track the plausible candidates
    together and switch to optimizing whichever one the competition actually
    uses. Note that AUC only cares about ranking while log loss and Brier
    punish miscalibration, so the choice changes whether calibration matters.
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
