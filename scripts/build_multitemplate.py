"""Build the severity-graded template bank and measure whether it helps.

Three questions, in the order that decides whether to keep going:

1. Do the bins order severity? The templates are built without labels, so if
   the label rate does not rise monotonically across bins the severity proxy is
   not measuring severity and nothing downstream is meaningful.

2. Does matching reduce the label-dependent alignment bias? This is the actual
   motivation. On this dataset the bright-voxel centroid of a pathologic scan
   sits about 1.75 voxels below a normal one, and single-template registration
   left 1.93 voxels of it. If matching to a severity-appropriate template does
   not shrink that, the mechanism is not working here whatever the literature
   reports elsewhere.

3. Do the match features carry signal on their own?

Writes multitemplate.npz (the bank) and multitemplate_features.csv.

Usage:
    python scripts/build_multitemplate.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dat.features import load_rois  # noqa: E402
from dat.multitemplate import (  # noqa: E402
    N_TEMPLATES,
    build_templates,
    match,
    match_features,
    severity_score,
)
from dat.register import estimate_shift, load_template  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))


def bright_centroid_z(volume: np.ndarray) -> float:
    """z of the centroid of the brightest 1% of voxels."""
    thresh = np.quantile(volume, 0.99)
    idx = np.argwhere(volume >= thresh)
    return float(idx[:, 2].mean()) if len(idx) else 0.0


def main() -> None:
    rois = load_rois()
    # Templates are built in the already-registered space, so the bank shares a
    # frame with the ROI masks and the single template it replaces.
    cache = np.load(DATA_DIR / "cache_train_reg.npy", mmap_mode="r")
    raw = np.load(DATA_DIR / "cache_train.npy", mmap_mode="r")
    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"]
    y = (
        pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
        .set_index("uid")["is_pathologic"]
        .reindex(uids)
        .to_numpy()
    )

    print(f"Building {N_TEMPLATES} templates from {cache.shape[0]} scans (labels not used)...")
    templates, edges = build_templates(cache, rois)
    scores = np.array([severity_score(np.asarray(cache[i]), rois) for i in range(cache.shape[0])])
    assign = np.clip(np.digitize(scores, edges[1:-1]), 0, N_TEMPLATES - 1)

    print("\n1. Do the bins order severity? (label rate should rise monotonically)")
    print(f"{'bin':>4} {'n':>6} {'uptake':>9} {'pathologic':>11} {'peak':>8}")
    for b in range(N_TEMPLATES):
        k = assign == b
        print(
            f"{b:>4} {k.sum():6d} {scores[k].mean():9.3f} {y[k].mean():11.3f} "
            f"{templates[b].max():8.3f}"
        )

    print(f"\nMatching every scan against the bank ({N_TEMPLATES} alignments each)...")
    single = load_template()
    start = time.time()
    rows, best_ids, shifts_multi, shifts_single = [], [], [], []
    for i in range(raw.shape[0]):
        vol = np.asarray(raw[i], dtype=np.float32)
        best, shift, nccs = match(vol, templates)
        rows.append(match_features(nccs, best))
        best_ids.append(best)
        shifts_multi.append(shift)
        shifts_single.append(estimate_shift(vol, single))
        if (i + 1) % 300 == 0:
            print(f"  {i + 1}/{raw.shape[0]}  ({(time.time() - start) / (i + 1):.2f}s/scan)", flush=True)

    best_ids = np.array(best_ids)
    shifts_multi = np.array(shifts_multi)
    shifts_single = np.array(shifts_single)

    print("\n2. Does matching reduce the label-dependent alignment bias?")
    # Bias = difference in mean applied z-shift between the classes. A method
    # that aligns on anatomy should apply the same correction regardless of
    # diagnosis; one driven by the hotspot will not.
    for name, sh in (("single template", shifts_single), ("multi-template ", shifts_multi)):
        d = sh[y == 1, 2].mean() - sh[y == 0, 2].mean()
        print(f"  {name}: mean z-shift  normal {sh[y == 0, 2].mean():+.3f}  "
              f"pathologic {sh[y == 1, 2].mean():+.3f}   difference {d:+.3f} vox")

    print("\n   agreement between the two: "
          f"{np.abs(shifts_multi - shifts_single).mean(axis=0).round(2)} mean |diff| per axis")
    print(f"   best-template index vs label: correlation {np.corrcoef(best_ids, y)[0, 1]:+.3f}")

    feats = pd.DataFrame(rows)
    feats.insert(0, "uid", uids.values)
    feats.to_csv(DATA_DIR / "multitemplate_features.csv", index=False)
    np.savez_compressed(DATA_DIR / "multitemplate.npz", templates=templates, edges=edges)

    print("\n3. Univariate signal in the match features (AUC, 0.5 = none):")
    from sklearn.metrics import roc_auc_score

    for c in feats.columns:
        if c == "uid":
            continue
        v = feats[c].to_numpy()
        auc = roc_auc_score(y, v)
        print(f"  {c:16s} {max(auc, 1 - auc):.4f}")

    print(f"\nWrote multitemplate.npz and multitemplate_features.csv "
          f"({(time.time() - start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
