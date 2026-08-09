"""How much of our cross-validated score is selection bias?

The concern is concrete. Grouped cross-validation already fits each model
without the center it is scored on, so model-fitting bias is handled. But every
decision layered on top of those predictions -- the three blend weights, the
clip bound, which streams to include at all -- was chosen by looking at
out-of-fold predictions covering *every* center, including the ones the choice
is then evaluated on. Dozens of such decisions have accumulated.

If a real share of the 0.020 gap between cross-validation (0.2498) and the
leaderboard (0.2695) is optimism rather than distribution shift, then no
modelling change touches it, and we have been tuning against a number that has
quietly drifted from the truth. Resolution shift has already been eliminated as
the explanation, so this is the leading remaining candidate.

The test nests the selection. For each center in turn, weights and clip are
chosen using only the other centers and then applied to that center once. Pool
those held-out predictions and the result is what this pipeline scores when
nothing about the evaluated data informed the choice. The difference against
the usual in-sample selection is the bias, measured rather than argued about.

Costs no submissions and no GPU: the per-stream out-of-fold predictions already
exist, and only the choices made from them are being re-derived.

A caveat on scope, since it would be easy to overclaim. This measures the bias
in choices made *from* out-of-fold predictions. It cannot measure bias in
choices made earlier -- the feature set, the architectures, the epoch counts,
the slab geometry -- because those are baked into the predictions themselves.
Undoing that would mean rebuilding every stream from scratch per center. So the
number here is a lower bound on total selection bias, not the whole of it.

Usage:
    python scripts/holdout_center.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dat.validation import infer_center  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))

CLIP_GRID = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)
STEP = 0.05


def weight_grid(step: float = STEP):
    """All three-stream weightings on a simplex, at `step` resolution."""
    out = []
    for a in np.arange(0.0, 1.0 + 1e-9, step):
        for b in np.arange(0.0, 1.0 - a + 1e-9, step):
            out.append((round(float(a), 2), round(float(b), 2), round(float(1 - a - b), 2)))
    return out


def main() -> None:
    from sklearn.metrics import log_loss, roc_auc_score

    z = np.load(DATA_DIR / "shift_oof.npz")
    streams = np.stack([z["cls_2.0"], z["cnn_2.0"], z["slab_2.0"]])

    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"]
    y = (
        pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
        .set_index("uid")["is_pathologic"]
        .reindex(uids)
        .to_numpy()
    )
    geometry = pd.read_csv(DATA_DIR / "geometry.csv").set_index("uid").reindex(uids).reset_index()
    centers = infer_center(geometry).to_numpy()

    grid = weight_grid()

    def score(mask, w, clip):
        p = np.tensordot(np.array(w), streams[:, mask], axes=1)
        bound = max(clip, 1e-6)
        return log_loss(y[mask], np.clip(p, bound, 1 - bound), labels=[0, 1])

    def choose(mask):
        best = (np.inf, None, None)
        for w in grid:
            for clip in CLIP_GRID:
                loss = score(mask, w, clip)
                if loss < best[0]:
                    best = (loss, w, clip)
        return best[1], best[2]

    everything = np.ones(len(y), dtype=bool)
    w_all, clip_all = choose(everything)
    optimistic = score(everything, w_all, clip_all)

    print(f"Selecting on all data: weights {w_all}, clip {clip_all:g}  ->  {optimistic:.4f}")
    print("  (this is the number we have been quoting and shipping against)\n")

    print("Nested: choose on the other centers, apply to this one.")
    print(f"{'center':>8} {'n':>5} {'chosen weights':>20} {'clip':>6} {'loss here':>10} {'in-sample':>10}")
    honest = np.zeros(len(y))
    for c in sorted(set(centers)):
        held = centers == c
        rest = ~held
        w, clip = choose(rest)
        p = np.tensordot(np.array(w), streams[:, held], axes=1)
        bound = max(clip, 1e-6)
        honest[held] = np.clip(p, bound, 1 - bound)

        here = log_loss(y[held], honest[held], labels=[0, 1]) if len(set(y[held])) > 1 else float("nan")
        in_sample = score(held, w_all, clip_all) if len(set(y[held])) > 1 else float("nan")
        print(f"{str(c):>8} {held.sum():5d} {str(w):>20} {clip:6.3f} {here:10.4f} {in_sample:10.4f}")

    pooled = log_loss(y, honest, labels=[0, 1])
    print(f"\npooled, nested selection : {pooled:.4f}  auc {roc_auc_score(y, honest):.4f}")
    print(f"pooled, in-sample        : {optimistic:.4f}")
    print(f"selection bias           : {pooled - optimistic:+.4f}")

    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), size=(4000, len(y)))
    ins = np.clip(
        np.tensordot(np.array(w_all), streams, axes=1), max(clip_all, 1e-6), 1 - max(clip_all, 1e-6)
    )

    def bl(p):
        return (-(y * np.log(p) + (1 - y) * np.log(1 - p)))[idx].mean(axis=1)

    d = bl(honest) - bl(ins)
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"                           95% CI [{lo:+.4f},{hi:+.4f}]")

    gap = 0.2695 - 0.2498
    print(f"\nObserved CV-to-leaderboard gap: {gap:+.4f}")
    share = (pooled - optimistic) / gap if gap else float("nan")
    print(f"Share of it explained by this: {share:.0%}")
    print(
        "\nWhatever is left over is not selection bias in the blend parameters,\n"
        "and (per calibrate_for_shift.py) not resolution shift either."
    )


if __name__ == "__main__":
    main()
