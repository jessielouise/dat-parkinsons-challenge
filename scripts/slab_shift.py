"""Score saved slab fold-models across simulated acquisition spacings.

The gate, not the CV number. Every score this project computes at native
resolution is drawn from the same seven scanners as the training data, and the
leaderboard is not. Blur augmentation, hottest-voxel SBRs and the
multi-resolution slab all tied at native resolution, won under simulated shift,
shipped on that basis, and moved the rank from #35 to #15 -- so a slab variant
is judged on the whole curve rather than at one point on it.

Where scripts/stress_test.py blurs volumes and re-extracts classical features,
this resamples them through a coarser grid and back, which is the faithful
operator: partial-volume effects, interpolation artifacts and genuine
information loss, not just smoothing.

Only the evaluation data is shifted. The models are the ones already fitted and
saved, each scored against its own held-out center, so this measures
degradation rather than refitting anything. That also makes it the right tool
for an inference-time change: training here is not bit-reproducible, because
cuDNN's convolution backward picks nondeterministic kernels, so comparing a
retrained variant mixes the change with a fresh draw of seed noise worth about
0.002.

Usage:
    python scripts/slab_shift.py slab_deepblk slab_ls
    python scripts/slab_shift.py slab_deepblk --tta geom
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from dat.cnn import NATIVE_SPACINGS  # noqa: E402
from dat.features import load_rois  # noqa: E402
from dat.slab import SLAB_SIZE, SLAB_SLICES, SlabNet, make_slab, tta_logits  # noqa: E402
from dat.validation import grouped_folds, infer_center, report  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))

# The spacings shift_oof.npz already caches the classical and 3D-CNN streams
# at. They differ from NATIVE_SPACINGS in one place -- 3.5 rather than 3.3 --
# so building the slab curve on these lets it be blended against that cache
# without recomputing the other two streams.
CACHED_SPACINGS = (2.0, 2.46, 3.0, 3.5, 3.9, 4.42)


def slabs_at(cache, rois, spacing, device, base=2.0, slices=SLAB_SLICES, size=SLAB_SIZE):
    """Every volume resampled to `spacing` and back, then projected.

    The round trip has to happen in 3D, before the projection: a coarse
    acquisition loses information across slices, and projecting first would
    hide exactly the loss this is trying to simulate.
    """
    rows = []
    for start in range(0, cache.shape[0], 64):
        block = np.asarray(cache[start : start + 64], dtype=np.float32)
        if spacing > base:
            t = torch.from_numpy(block.copy()).unsqueeze(1).to(device)
            coarse = torch.nn.functional.interpolate(
                t, scale_factor=base / spacing, mode="trilinear", align_corners=False
            )
            t = torch.nn.functional.interpolate(
                coarse, size=t.shape[2:], mode="trilinear", align_corners=False
            )
            block = t.squeeze(1).cpu().numpy()
        rows.extend(make_slab(v, rois, axis=2, slices=slices, size=size) for v in block)
    return np.stack(rows)


@torch.no_grad()
def score(model, X, device, tta):
    out = []
    for i in range(0, len(X), 64):
        xb = torch.from_numpy(X[i : i + 64]).unsqueeze(1).to(device)
        out.append(tta_logits(model, xb, mode=tta).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+", help="Slab tags whose fold weights to score.")
    ap.add_argument("--tta", default="mirror", choices=("none", "mirror", "geom"))
    ap.add_argument("--widths", default="16,32,64")
    ap.add_argument("--blocks", default="2,2,3", help="Defaults to the shipped 2/2/3.")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--slices", type=int, default=SLAB_SLICES)
    ap.add_argument("--size", type=int, default=SLAB_SIZE)
    ap.add_argument("--cached-spacings", action="store_true",
                    help="Use the spacings shift_oof.npz caches, so the result can be blended "
                         "against it without recomputing the other two streams.")
    ap.add_argument("--save", help="Write per-spacing logits to this .npz.")
    args = ap.parse_args()

    arch = {
        "widths": tuple(int(w) for w in args.widths.split(",")),
        "blocks": tuple(int(b) for b in args.blocks.split(",")),
        "dropout": args.dropout,
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"]
    y = (
        pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
        .set_index("uid")["is_pathologic"]
        .reindex(uids)
        .to_numpy()
    )
    geometry = pd.read_csv(DATA_DIR / "geometry.csv").set_index("uid").reindex(uids).reset_index()
    folds = list(grouped_folds(pd.Series(y), infer_center(geometry)))
    rois = load_rois(REPO / "rois_reg.npz")
    cache = np.load(DATA_DIR / "cache_train_reg.npy", mmap_mode="r")

    models = {}
    for tag in args.tags:
        models[tag] = []
        for k in range(1, len(folds) + 1):
            m = SlabNet(**arch)
            m.load_state_dict(
                torch.load(
                    DATA_DIR / f"{tag}_fold{k}_seed0.pt", map_location=device, weights_only=True
                )
            )
            models[tag].append(m.to(device).eval())

    spacings = CACHED_SPACINGS if (args.save or args.cached_spacings) else NATIVE_SPACINGS
    print(f"tta={args.tta}  arch={arch['widths']}/{arch['blocks']}  device={device}\n")
    print(f"{'spacing':>8s}  " + "  ".join(f"{t:>18s}" for t in args.tags))

    curves = {t: [] for t in args.tags}
    saved = {}
    for sp in spacings:
        X = slabs_at(cache, rois, sp, device, slices=args.slices, size=args.size)
        cells = []
        for tag in args.tags:
            z = np.zeros(len(y))
            for (_, va), m in zip(folds, models[tag]):
                z[va] = score(m, X[va], device, args.tta)
            saved[f"{tag}_{sp}"] = z
            s = report(y, 1.0 / (1.0 + np.exp(-z)))
            curves[tag].append(s["log_loss"])
            cells.append(f"{s['log_loss']:8.4f} /{s['auc']:7.4f}")
        print(f"{sp:8.2f}  " + "  ".join(cells), flush=True)

    if args.save:
        np.savez(args.save, **saved)
        print(f"\nWrote {args.save}")

    # Degradation is measured against native, and the shipped multi-resolution
    # slab makes it negative: fitted to the average of the acquisition range,
    # it finds coarse volumes on-distribution and the pristine one slightly off.
    print(f"\n{'tag':>18s}  {'native':>8s}  {'worst':>8s}  {'degradation':>11s}")
    for tag in args.tags:
        c = curves[tag]
        print(f"{tag:>18s}  {c[0]:8.4f}  {max(c):8.4f}  {max(c) - c[0]:+11.4f}")


if __name__ == "__main__":
    main()
