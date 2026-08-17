"""How much log loss is the ranking forcing, and how much is confidence costing?

The board is log loss, and by 2026-08-17 the project had run out of ideas
without knowing how much room was left for any of them. This answers that
directly rather than by trying things.

Log loss splits into what a ranking makes unavoidable and what miscalibration
adds on top. The first is measured here by degrading our own out-of-fold
ranking with noise until its auc matches a target, then fitting isotonic
regression to it *in sample*. That fit is optimistic by construction -- it sees
the labels it is scored on -- so the number it returns is a genuine lower bound
on what any calibration of a ranking that good could achieve.

Subtract it from an observed board score and what remains is the most that
better calibration could ever be worth.

The answer as of submission 4 (0.2657 at auc 0.9542):

    auc      best possible log loss
    0.9632   0.2298
    0.9617   0.2364
    0.9551   0.2541
    0.9516   0.2645

so the floor at 0.9542 is about 0.2579 and the calibration headroom is at most
0.0078. Reaching the podium at 0.2482 needs auc 0.9573 even with perfect
calibration -- +0.003 over the board's 0.9542, which sits on the label ceiling
measured in scripts/label_ceiling.py.

Usage:
    python scripts/loss_budget.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))

BOARD_LOSS, BOARD_AUC = 0.2657, 0.9542
TARGETS = {"top-5 (0.2560)": 0.2560, "podium (0.2482)": 0.2482}


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def main() -> None:
    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"]
    y = (
        pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
        .set_index("uid")["is_pathologic"]
        .reindex(uids)
        .to_numpy()
    )
    z = np.load(DATA_DIR / "shift_oof.npz")
    slab = pd.read_csv(DATA_DIR / "slab_deepblk_oof.csv")
    slab = pd.DataFrame({"uid": uids}).merge(slab[["uid", "logit"]], on="uid")
    slab = 1.0 / (1.0 + np.exp(-slab["logit"].to_numpy()))
    blend = 0.25 * z["cls_2.0"] + 0.15 * z["cnn_2.0"] + 0.60 * slab

    rng = np.random.default_rng(0)
    base = logit(blend)

    def floor_at(target_auc: float) -> tuple[float, float]:
        """Lower bound on log loss for any calibration of a ranking this good."""
        lo, hi = 0.0, 4.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if roc_auc_score(y, base + rng.normal(0, mid, len(y))) > target_auc:
                lo = mid
            else:
                hi = mid
        noisy = base + rng.normal(0, (lo + hi) / 2, len(y))
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4)
        return roc_auc_score(y, noisy), log_loss(y, iso.fit(noisy, y).predict(noisy))

    print(f"observed board: {BOARD_LOSS:.4f} at auc {BOARD_AUC:.4f}\n")
    print(f"{'auc':>8} {'best possible log loss':>24}")
    for a in (0.9638, 0.9600, BOARD_AUC, 0.9500):
        got, fl = floor_at(a)
        print(f"{got:8.4f} {fl:24.4f}")

    _, floor = floor_at(BOARD_AUC)
    print(f"\nfloor at the board's auc : {floor:.4f}")
    print(f"calibration headroom     : {BOARD_LOSS - floor:.4f}  (an upper bound --")
    print("  the isotonic fit is in-sample, so the true floor sits above this)\n")

    for name, target in TARGETS.items():
        lo, hi = BOARD_AUC, 0.995
        for _ in range(30):
            mid = (lo + hi) / 2
            if floor_at(mid)[1] > target:
                lo = mid
            else:
                hi = mid
        need = (lo + hi) / 2
        print(f"{name:16s} needs auc {need:.4f}  ({need - BOARD_AUC:+.4f} on the board)")


if __name__ == "__main__":
    main()
