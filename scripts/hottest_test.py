"""Does averaging the hottest N voxels survive misregistration better?

The claim being tested is specific. A plain mask average is only as good as the
mask's placement: displace the volume and the average starts quietly including
skull or excluding putamen. Averaging a fixed count of the brightest voxels
inside an oversized mask should not care, because the striatum stays inside the
mask under any plausible misalignment and only *which* voxels are averaged
changes.

That matters here because every attempt to fix alignment directly has failed.
Single-template registration left a label-dependent shift of -0.176 voxels
between classes, and the severity-graded template bank built on top of it
doubled that to -0.345. If the features can be made insensitive to the error
instead, the error stops mattering.

So this does not test accuracy at perfect registration -- it tests the slope.
Volumes are displaced by increasing amounts in a random direction, features are
recomputed, and a model trained on undisplaced data is scored on each. The
feature set whose performance decays more slowly is the one to ship, even if it
starts marginally lower.

Usage:
    python scripts/hottest_test.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dat.features import derived, hottest_sbr, load_rois, morphology_features  # noqa: E402
from dat.features import shape_features, specific_binding_ratios  # noqa: E402
from dat.validation import grouped_folds, infer_center  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))

# Displacements in voxels of the 2mm grid. Registration residuals measured on
# this dataset run to a couple of voxels, so 1-3 is the realistic range and 4 is
# past it.
SHIFTS = (0.0, 1.0, 2.0, 3.0, 4.0)


def both_feature_sets(volume, rois):
    """Return (base features, hottest-voxel features) for one volume."""
    sbr = specific_binding_ratios(volume, rois)
    base = {**sbr, **derived(sbr), **shape_features(volume, rois), **morphology_features(volume, rois)}
    return base, hottest_sbr(volume, rois)


def main() -> None:
    from sklearn.metrics import log_loss, roc_auc_score

    import calibrate as C

    rois = load_rois()
    cache = np.load(DATA_DIR / "cache_train_reg.npy", mmap_mode="r")
    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"]
    y = (
        pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
        .set_index("uid")["is_pathologic"]
        .reindex(uids)
        .to_numpy()
    )
    geometry = pd.read_csv(DATA_DIR / "geometry.csv").set_index("uid").reindex(uids).reset_index()
    centers = infer_center(geometry)

    # One fixed random direction per scan, so the displacement is a genuine
    # misregistration rather than a systematic translation the model could
    # learn to undo.
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(cache.shape[0], 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    BASE, HOT = {}, {}
    for d in SHIFTS:
        b_rows, h_rows = [], []
        for i in range(cache.shape[0]):
            vol = np.asarray(cache[i], dtype=np.float32)
            if d > 0:
                vol = ndimage.shift(vol, dirs[i] * d, order=1, mode="constant", cval=0.0)
            b, h = both_feature_sets(vol, rois)
            b_rows.append(b)
            h_rows.append(h)
        BASE[d] = pd.DataFrame(b_rows)
        HOT[d] = pd.DataFrame(h_rows)
        print(f"  displacement {d} voxels done", flush=True)

    cols_b = list(BASE[0.0].columns)
    cols_h = list(HOT[0.0].columns)

    def matrix(d, which):
        if which == "base":
            df = BASE[d][cols_b]
        elif which == "hot":
            df = HOT[d][cols_h]
        else:
            df = pd.concat([BASE[d][cols_b], HOT[d][cols_h]], axis=1)
        return np.nan_to_num(df.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    folds = list(grouped_folds(pd.Series(y), centers))

    results = {}
    for which in ("base", "hot", "both"):
        oof = {d: np.zeros(len(y)) for d in SHIFTS}
        X0 = matrix(0.0, which)
        for train_idx, val_idx in folds:
            members = []
            for name in ("lgbm", "logreg"):
                m = C.BASE_MODELS[name]()
                m.fit(X0[train_idx], y[train_idx])
                members.append(m)
            for d in SHIFTS:
                Xd = matrix(d, which)
                oof[d][val_idx] = np.mean(
                    [m.predict_proba(Xd[val_idx])[:, 1] for m in members], axis=0
                )
        results[which] = oof
        print(f"  fitted {which} ({len(matrix(0.0, which)[0])} features)", flush=True)

    names = ["base", "hot", "both"]
    print("\nlog loss, by displacement applied at test time:")
    print(f"{'shift (vox)':>12} |" + "".join(f"{n:>10}" for n in names))
    print("-" * (13 + 10 * len(names)))
    for d in SHIFTS:
        cells = "".join(
            f"{log_loss(y, np.clip(results[n][d], 1e-6, 1 - 1e-6), labels=[0, 1]):10.4f}"
            for n in names
        )
        print(f"{d:12.1f} |{cells}")

    print("\nAUROC, same:")
    for d in SHIFTS:
        cells = "".join(f"{roc_auc_score(y, results[n][d]):10.4f}" for n in names)
        print(f"{d:12.1f} |{cells}")

    print(f"\ndegradation from 0 to {SHIFTS[-1]} voxels:")
    for n in names:
        a = log_loss(y, np.clip(results[n][SHIFTS[0]], 1e-6, 1 - 1e-6), labels=[0, 1])
        b = log_loss(y, np.clip(results[n][SHIFTS[-1]], 1e-6, 1 - 1e-6), labels=[0, 1])
        print(f"  {n:6s} {a:.4f} -> {b:.4f}   {b - a:+.4f}")


if __name__ == "__main__":
    main()
