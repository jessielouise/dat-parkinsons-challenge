"""Ask whether the residual errors are the model's fault or the labels'.

At some point label noise, not the model, bounds AUROC. This measures whether
that point has been reached rather than assuming either way.

The test has three steps.

First, find the scans that *every* stream gets wrong. The classical features,
the 3D CNN and the 2D slab read the striatum three different ways, so a scan
all three call wrong is not one model's variance. That is suggestive but not
sufficient -- the three streams correlate 0.88-0.92, so they can be wrong
together for a shared reason.

Second, check those scans against a marker that is not a model output at all:
worst-side putamen SBR, the standard clinical quantitative discriminator. If a
scan labelled pathologic has an SBR indistinguishable from the confirmed-normal
population, its image carries no dopaminergic deficit, and no model reading
that image can classify it. That is the difference between a hard case and an
impossible one.

Third, price it. Flipping the k worst-loss labels shows how much label change
would be needed to reach a target AUROC. This is circular by construction --
it cannot show labels are wrong -- so read it only as "what 0.99 would cost",
not as evidence.

The known confound, stated rather than hidden: the unanimous-error set is
partly selected by a model that consumes SBR features, so the mismatch rate it
reports is not an unbiased estimate. The SBR values themselves are an absolute
reference and are not affected by that.

Usage:
    python scripts/label_ceiling.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from dat.calibration import apply_clip  # noqa: E402
from dat.validation import infer_center, report  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))

SHIPPED_W = (0.25, 0.15, 0.60)
SHIPPED_CLIP = 0.005


def load_stream(tag: str, uids: pd.Series) -> np.ndarray:
    o = pd.read_csv(DATA_DIR / f"{tag}_oof.csv").set_index("uid")["logit"].reindex(uids)
    return 1.0 / (1.0 + np.exp(-o.to_numpy()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", default="cnnblur")
    ap.add_argument("--slab", default="slab_deepblk")
    args = ap.parse_args()

    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"]
    y = (
        pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
        .set_index("uid")["is_pathologic"]
        .reindex(uids)
        .to_numpy()
    )
    geometry = pd.read_csv(DATA_DIR / "geometry.csv").set_index("uid").reindex(uids).reset_index()
    center = infer_center(geometry).to_numpy()
    feats = pd.read_csv(DATA_DIR / "features.csv").set_index("uid").reindex(uids)

    cache = DATA_DIR / "classical_nested_oof.npy"
    if not cache.exists():
        raise SystemExit("Run scripts/blend_variant.py once to build classical_nested_oof.npy")
    cls = np.load(cache)
    streams = np.stack([cls, load_stream(args.cnn, uids), load_stream(args.slab, uids)])
    p = apply_clip(sum(w * s for w, s in zip(SHIPPED_W, streams)), SHIPPED_CLIP)

    s = report(y, p)
    print(f"blend: log_loss={s['log_loss']:.4f} auc={s['auc']:.4f}  n={len(y)}  "
          f"prevalence={y.mean():.3f}")

    # 1. Scans every stream gets wrong.
    unanimous = ((streams > 0.5).all(0) & (y == 0)) | ((streams < 0.5).all(0) & (y == 1))
    misclassified = (p > 0.5) != (y == 1)
    print(f"\nmisclassified at 0.5:        {misclassified.sum():4d} "
          f"({100 * misclassified.mean():.1f}%)")
    print(f"wrong in all three streams:  {unanimous.sum():4d} "
          f"({100 * unanimous.sum() / misclassified.sum():.0f}% of errors, "
          f"{100 * unanimous.mean():.1f}% of the data)")
    print(f"  labelled pathologic, read as normal: {(unanimous & (y == 1)).sum():3d}")
    print(f"  labelled normal, read as pathologic: {(unanimous & (y == 0)).sum():3d}")

    print("\nper center -- an acquisition artifact would concentrate, a label "
          "problem would not:")
    for c in sorted(set(center)):
        m = center == c
        print(f"  {c:>6}  {unanimous[m].sum():3d} / {m.sum():4d}  {100 * unanimous[m].mean():5.1f}%")

    # 2. The non-model reference.
    sbr = np.minimum(feats["sbr_putamen_left"], feats["sbr_putamen_right"]).to_numpy()
    groups = {
        "normals, classified right": (y == 0) & ~unanimous,
        "pathologic, classified right": (y == 1) & ~unanimous,
        "unanimous error, labelled path.": (y == 1) & unanimous,
        "unanimous error, labelled normal": (y == 0) & unanimous,
    }
    print(f"\nworst-side putamen SBR, the clinical discriminator:")
    print(f"{'group':34s} {'n':>4s} {'mean':>7s} {'median':>7s} {'p10':>7s} {'p90':>7s}")
    for k, m in groups.items():
        v = sbr[m]
        print(f"{k:34s} {m.sum():4d} {v.mean():7.3f} {np.median(v):7.3f} "
              f"{np.percentile(v, 10):7.3f} {np.percentile(v, 90):7.3f}")

    normal = sbr[(y == 0) & ~unanimous]
    swedd = sbr[(y == 1) & unanimous]
    lo, hi = np.percentile(normal, [5, 95])
    print(f"\nnormal reference 5-95 pct: [{lo:.3f}, {hi:.3f}]")
    print(f"of {len(swedd)} pathologic-labelled unanimous errors, "
          f"{(swedd >= lo).sum()} sit inside it ({100 * (swedd >= lo).mean():.0f}%)")
    print(f"  vs true normals:    Mann-Whitney p={stats.mannwhitneyu(swedd, normal).pvalue:.4f}")
    print(f"  vs true pathologic: Mann-Whitney p="
          f"{stats.mannwhitneyu(swedd, sbr[(y == 1) & ~unanimous]).pvalue:.2e}")
    print(f"  SWEDD-like rate among pathologic-labelled scans: "
          f"{100 * len(swedd) / (y == 1).sum():.1f}%  (published: 5-15%)")

    # 3. What a target would cost. Circular -- a price, not evidence.
    order = np.argsort(-(-(y * np.log(p) + (1 - y) * np.log(1 - p))))
    print("\nwhat reaching a given auc would cost in flipped labels "
          "(circular by construction -- a price, not evidence):")
    for k in (10, 20, 40, 60, 80):
        y2 = y.copy()
        y2[order[:k]] = 1 - y2[order[:k]]
        print(f"  flip {k:3d} worst -> auc {roc_auc_score(y2, p):.4f}")


if __name__ == "__main__":
    main()
