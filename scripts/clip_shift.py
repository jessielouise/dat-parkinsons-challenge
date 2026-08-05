"""Choose the clip bound so it survives a center it has never seen.

Motivated by a measured failure, not a hunch. The first leaderboard submission
scored AUROC 0.9046 against a cross-validated 0.9086 -- discrimination
transferred almost exactly -- but log loss came in at 0.4049 against a
cross-validated 0.3800. Same ranking quality, worse probabilities: the model
was overconfident on the test set specifically.

The cause is in how the bound was picked. `best_clip` chooses the value
minimizing log loss over out-of-fold predictions, but those predictions come
from folds whose centers are all represented in training. The competition test
set contains centers the model has never seen, where its predictions are
inherently less reliable and should therefore be less confident. The bound was
tuned on the optimistic case and shipped to the pessimistic one.

This script measures that gap directly instead of guessing at a correction. For
each held-out group it selects a bound using only the *other* groups and then
applies it to the held-out one, which is what actually happens at submission
time. Two groupings are reported:

  - the 5 grouped CV folds, matching how the model was validated;
  - leave-one-center-out, the closest available analogue to a single unseen
    center, and the more pessimistic of the two.

The output to act on is the spread of selected bounds across held-out groups.
A bound that every group agrees on is safe to ship. A bound that varies widely
means the optimum is unstable and the conservative end of the range is the
defensible choice, because log loss punishes overconfidence far more steeply
than it punishes underconfidence.

Usage:
    python scripts/clip_shift.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dat.calibration import apply_clip, best_clip  # noqa: E402
from dat.validation import grouped_folds, infer_center  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))

# Wider than the default grid: the whole question is whether the honest optimum
# sits further out than the in-sample one, so the grid must not truncate it.
GRID = (0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.13, 0.16, 0.20)

BLEND_WEIGHT = 0.7  # CNN weight selected by scripts/blend_cnn.py


def raw_oof(X, y, groups, n_splits=5, seed=0):
    """Out-of-fold predictions with NO calibration and NO clip applied.

    Necessary because calibrate.nested_oof clips inside each fold, so its
    output is already bounded. Selecting a bound on top of that measures
    nothing: the answer comes back as "zero further clipping needed"
    regardless of how overconfident the underlying model actually is. The
    question here is what bound the *unbounded* predictions want.
    """
    import calibrate as C

    preds = np.zeros(len(y), dtype=np.float64)
    for train_idx, val_idx in grouped_folds(pd.Series(y), groups, n_splits=n_splits, seed=seed):
        members = []
        for name in ("lgbm", "logreg"):
            m = C.BASE_MODELS[name]()
            m.fit(X[train_idx], y[train_idx])
            members.append(m.predict_proba(X[val_idx])[:, 1])
        preds[val_idx] = np.mean(members, axis=0)
    return preds


def held_out_clip_loss(y, p, splits, label):
    """Select the bound on everything except each group, apply it to that group.

    This is the number that matters: it is what a bound chosen from data you
    have generalizes to on data you do not.
    """
    from sklearn.metrics import log_loss

    out = np.zeros(len(y))
    chosen = []
    for name, idx in splits:
        rest = np.setdiff1d(np.arange(len(y)), idx)
        bound, _ = best_clip(y[rest], p[rest], grid=GRID)
        chosen.append((name, bound))
        out[idx] = apply_clip(p[idx], bound)

    honest = log_loss(y, out, labels=[0, 1])
    in_sample_bound, in_sample = best_clip(y, p, grid=GRID)

    print(f"\n--- {label} ---")
    print(f"  bound chosen in-sample (optimistic): {in_sample_bound:g}  -> log_loss {in_sample:.4f}")
    print(f"  bound chosen on other groups        : log_loss {honest:.4f}")
    print(f"  cost of the optimism                : {honest - in_sample:+.4f}")
    print("  bound selected per held-out group:")
    for name, bound in chosen:
        print(f"    {str(name):>12s}  {bound:g}")
    return [b for _, b in chosen]


def main() -> None:
    import calibrate as C

    feats = pd.read_csv(DATA_DIR / "features.csv")
    labels = pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
    geometry = pd.read_csv(DATA_DIR / "geometry.csv")

    df = feats.merge(labels, on="uid").merge(geometry[["uid", "zoom_x"]], on="uid")
    df["center"] = infer_center(df)

    cols = [c for c in feats.columns if c != "uid"]
    X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    y = df["is_pathologic"].to_numpy()

    print("Recomputing classical out-of-fold predictions (unclipped)...")
    classical = raw_oof(X, y, df["center"])

    preds = {"classical only (what was submitted)": classical}

    cnn_path = DATA_DIR / "cnn_oof.csv"
    if cnn_path.exists():
        cnn = pd.read_csv(cnn_path)
        merged = df[["uid"]].merge(cnn[["uid", "logit"]], on="uid", how="left")
        cnn_prob = 1.0 / (1.0 + np.exp(-merged["logit"].to_numpy()))
        blend = (1 - BLEND_WEIGHT) * classical + BLEND_WEIGHT * cnn_prob
        preds[f"blend (w={BLEND_WEIGHT} cnn)"] = blend
    else:
        print(f"(no {cnn_path}, skipping the blend)")

    fold_splits = [
        (f"fold{k}", val) for k, (_, val) in enumerate(grouped_folds(pd.Series(y), df["center"]), 1)
    ]
    center_splits = [
        (c, np.flatnonzero((df["center"] == c).to_numpy())) for c in sorted(df["center"].unique())
    ]

    for name, p in preds.items():
        print(f"\n{'=' * 62}\n{name}\n{'=' * 62}")
        held_out_clip_loss(y, p, fold_splits, "grouped 5-fold, bound from other folds")
        bounds = held_out_clip_loss(y, p, center_splits, "leave-one-center-out")

        lo, hi = min(bounds), max(bounds)
        rec = float(np.median(bounds))
        print(f"\n  per-center bounds span [{lo:g}, {hi:g}], median {rec:g}")
        print(
            "  -> ship the median or higher. Log loss punishes overconfidence"
            "\n     far more steeply than underconfidence, so when the optimum is"
            "\n     unstable the conservative end is the cheaper mistake."
        )


if __name__ == "__main__":
    main()
