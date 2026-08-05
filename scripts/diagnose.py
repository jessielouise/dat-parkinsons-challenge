"""Investigate the two known weak spots: clipped registrations, and center 3.3.

Neither is a tuning question. Both are cases where the pipeline is doing
something wrong rather than something suboptimal, and wrong behaviour on a
subgroup costs more on unseen centers than it does in cross-validation, where
the subgroup is diluted by everything else.

1. Registration that hit the search limit. A correlation peak on the boundary
   of the search window is not an estimate -- it is just as far as the search
   was allowed to look -- so the scan gets displaced by a large arbitrary
   amount. This reports which scans, what they have in common, and how the
   model scores on them.

2. Center 3.3 scores 0.759 log loss against a 0.688 base rate, i.e. worse than
   predicting the prior. With n=39 that could be noise, so this checks whether
   it is: label balance, geometry, registration health, and whether the errors
   are concentrated or spread.

Usage:
    python scripts/diagnose.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dat.register import MAX_SHIFT, estimate_shift, is_clipped, load_template  # noqa: E402
from dat.validation import infer_center  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))


def main() -> None:
    from sklearn.metrics import log_loss, roc_auc_score

    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"]
    labels = pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv").set_index("uid")["is_pathologic"]
    geometry = pd.read_csv(DATA_DIR / "geometry.csv").set_index("uid").reindex(uids).reset_index()
    y = labels.reindex(uids).to_numpy()
    centers = infer_center(geometry)

    # Recompute the shift each scan was given, from the UNREGISTERED cache.
    X = np.load(DATA_DIR / "cache_train.npy", mmap_mode="r")
    template = load_template()
    print(f"Recomputing registration shifts for {len(uids)} volumes...")
    shifts = np.array([estimate_shift(np.asarray(X[i]), template) for i in range(X.shape[0])])
    clipped = np.array([is_clipped(s) for s in shifts])

    df = pd.DataFrame(
        {
            "uid": uids,
            "y": y,
            "center": centers,
            "clipped": clipped,
            "shift_mag": np.abs(shifts).max(axis=1),
            "fov_z": geometry["fov_z"],
            "zoom_z": geometry["zoom_z"],
            "shape_z": geometry["shape_z"],
            "oblique": geometry["oblique"],
        }
    )

    # Attach predictions if a CNN/blend out-of-fold file exists.
    pred = None
    for name in ("cnn_oof.csv",):
        p = DATA_DIR / name
        if p.exists():
            oof = pd.read_csv(p)[["uid", "prob"]]
            df = df.merge(oof, on="uid", how="left")
            pred = "prob"
            break

    print(f"\n{'=' * 62}\n1. CLIPPED REGISTRATIONS (peak at +/-{MAX_SHIFT} voxels)\n{'=' * 62}")
    n_clip = int(clipped.sum())
    print(f"{n_clip} of {len(df)} scans ({n_clip / len(df):.1%})")

    if n_clip:
        print("\ngeometry, clipped vs the rest (mean):")
        cmp = df.groupby("clipped")[["fov_z", "zoom_z", "shape_z", "oblique"]].mean()
        print(cmp.round(2).to_string())
        print("\ncenter breakdown of clipped scans:")
        print(df[df.clipped].center.value_counts().to_string())
        print(f"\nlabel rate: clipped {df[df.clipped].y.mean():.2f} vs rest {df[~df.clipped].y.mean():.2f}")

        if pred:
            for flag, sub in df.groupby("clipped"):
                if len(np.unique(sub.y)) > 1:
                    ll = log_loss(sub.y, np.clip(sub[pred], 1e-6, 1 - 1e-6), labels=[0, 1])
                    print(f"  {'clipped' if flag else 'rest   '}: n={len(sub):4d} log_loss={ll:.4f}")
            print("\n  If clipped scans score much worse, enable fallback_on_clip in")
            print("  register_to_template and rebuild the cache, features, and CNN.")

    print(f"\n{'=' * 62}\n2. PER-CENTER BREAKDOWN\n{'=' * 62}")
    rows = []
    for c, sub in df.groupby("center"):
        row = {
            "center": c,
            "n": len(sub),
            "pos_rate": sub.y.mean(),
            "clipped": int(sub.clipped.sum()),
            "mean_shift": sub.shift_mag.mean(),
            "zoom_z": sub.zoom_z.mean(),
            "oblique": sub.oblique.mean(),
        }
        if pred and len(np.unique(sub.y)) > 1:
            row["log_loss"] = log_loss(sub.y, np.clip(sub[pred], 1e-6, 1 - 1e-6), labels=[0, 1])
            row["auc"] = roc_auc_score(sub.y, sub[pred])
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("log_loss" if pred else "n", ascending=False)
    print(out.round(3).to_string(index=False))

    if pred and "3.3" in set(df.center):
        sub = df[df.center == "3.3"]
        print(f"\n{'=' * 62}\n3. CENTER 3.3 IN DETAIL (n={len(sub)})\n{'=' * 62}")
        print(f"positives: {int(sub.y.sum())}/{len(sub)}")
        # Is the loss spread across the group, or driven by a few scans?
        per = -(sub.y * np.log(sub[pred].clip(1e-6)) + (1 - sub.y) * np.log((1 - sub[pred]).clip(1e-6)))
        print(f"per-scan loss: median {per.median():.3f}  mean {per.mean():.3f}  max {per.max():.3f}")
        worst = per.nlargest(5)
        print(f"top 5 losses sum to {worst.sum():.1f} of {per.sum():.1f} total "
              f"({worst.sum() / per.sum():.0%})")
        print("\n  A few dominating scans means specific failures worth looking at.")
        print("  Loss spread evenly means the center is genuinely harder or shifted.")


if __name__ == "__main__":
    main()
