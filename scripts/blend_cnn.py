"""Blend the CNN's out-of-fold predictions with the classical model's.

Both sets of out-of-fold predictions come from the same grouped fold partition,
so every scan is scored by a CNN and by a LightGBM/logistic blend that were
each fit without seeing it. That is what makes combining them honest.

The expected shape of the result: the classical features and the CNN see
genuinely different things -- four region means and their ratios, versus
striatal shape -- so their errors should be less correlated than two variants
of either one. Under log loss that decorrelation is worth more than raw
accuracy, because the loss is convex and averaging cannot hurt in expectation.
This script measures whether that holds rather than assuming it.

The blend weight is chosen on out-of-fold data, which is a mild selection. With
one parameter on a coarse grid the optimism is small, but it is real, so the
weight-vs-loss curve is printed: a broad flat optimum is trustworthy, a sharp
spike at one grid point is a sign of fitting noise.

Usage:
    python scripts/blend_cnn.py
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
from dat.validation import infer_center, report  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))

WEIGHTS = tuple(np.round(np.arange(0.0, 1.01, 0.1), 2))


def main() -> None:
    cnn_path = DATA_DIR / "cnn_oof.csv"
    if not cnn_path.exists():
        raise SystemExit(f"No {cnn_path}. Run scripts/train_cnn.py first.")

    import calibrate as C

    feats = pd.read_csv(DATA_DIR / "features.csv")
    labels = pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
    geometry = pd.read_csv(DATA_DIR / "geometry.csv")
    cnn = pd.read_csv(cnn_path)

    df = feats.merge(labels, on="uid").merge(geometry[["uid", "zoom_x"]], on="uid")
    df["center"] = infer_center(df)
    df = df.merge(cnn[["uid", "logit"]], on="uid")

    cols = [c for c in feats.columns if c != "uid"]
    X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    y = df["is_pathologic"].to_numpy()

    print("Recomputing the classical out-of-fold predictions...")
    classical, _ = C.nested_oof(X, y, df["center"], method="none", blend=True)
    cnn_prob = 1.0 / (1.0 + np.exp(-df["logit"].to_numpy()))

    print(f"\n{'model':22s} {'log_loss':>9s} {'auc':>7s}")
    for name, p in (("classical", classical), ("cnn", np.clip(cnn_prob, 1e-6, 1 - 1e-6))):
        s = report(y, p)
        print(f"{name:22s} {s['log_loss']:9.4f} {s['auc']:7.4f}")

    corr = np.corrcoef(classical, cnn_prob)[0, 1]
    print(f"\nprediction correlation between the two: {corr:.4f}")
    print("(lower means more complementary, and more to gain from blending)")

    print(f"\n{'weight on cnn':>14s} {'log_loss':>9s} {'auc':>7s} {'clip':>6s}")
    best = (np.inf, None, None)
    for w in WEIGHTS:
        raw = (1 - w) * classical + w * cnn_prob
        clip, _ = best_clip(y, raw, grid=C.CLIP_GRID)
        p = apply_clip(raw, clip)
        s = report(y, p)
        marker = ""
        if s["log_loss"] < best[0]:
            best = (s["log_loss"], w, clip)
            marker = ""
        print(f"{w:14.1f} {s['log_loss']:9.4f} {s['auc']:7.4f} {clip:6.2f}{marker}")

    loss, w, clip = best
    print(f"\nBest: weight={w:.1f} clip={clip:g} log_loss={loss:.4f}")

    baseline = report(y, classical)["log_loss"]
    raw = (1 - w) * classical + w * cnn_prob
    blended = apply_clip(raw, clip)

    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), size=(4000, len(y)))

    def bl(p):
        return (-(y * np.log(p) + (1 - y) * np.log(1 - p)))[idx].mean(axis=1)

    diff = bl(blended) - bl(classical)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    verdict = "better" if hi < 0 else ("worse" if lo > 0 else "TIE")
    print(
        f"\nblend vs classical alone: {diff.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  {verdict}"
    )
    print(f"(classical alone {baseline:.4f} -> blended {loss:.4f})")


if __name__ == "__main__":
    main()
