"""How much does the pipeline lose when a scan arrives rotated?

`register_to_template` corrects translation and nothing else. Our seven centers
have a mean obliquity of 0.036, so the models have barely seen rotation and the
question has never come up. The competition dataset spans **ten** centers, so
the test set very likely contains centers we have never seen, and head
positioning convention is exactly the sort of thing that varies between sites.

This is the same instrument as scripts/slab_shift.py, pointed at a different
axis of variation. Resolution shift was measured, found to be handled, and
ruled out as the explanation for the CV-to-board gap. Rotation has never been
measured at all.

What makes it worth measuring rather than assuming: the fuzz test found that a
15-degree oblique affine moves the final probability by 0.132 while the pipeline
reports complete success. That is a silent misalignment, not a failure, so no
fallback fires and nothing in our validation would ever notice.

The volumes here are already registered, so rotating them simulates a scan that
arrives at an angle our registration cannot take out -- which is precisely the
case a new centre would present.

Usage:
    python scripts/rotation_stress.py
    python scripts/rotation_stress.py --tag slab_deepblk --angles 0,5,10,15
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from dat.features import load_rois  # noqa: E402
from dat.slab import SLAB_SIZE, SLAB_SLICES, SlabNet, make_slab  # noqa: E402
from dat.validation import grouped_folds, infer_center, report  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))
ARCH = {"widths": (16, 32, 64), "blocks": (2, 2, 3), "dropout": 0.3}


def rotate_batch(block: np.ndarray, degrees: float) -> np.ndarray:
    """In-plane rotation about the volume centre.

    axes=(1,2) is the transversal plane -- the one a head-positioning
    difference actually turns. Order 1 to match every other interpolation in
    this project; higher orders ring around the striatal peak.
    """
    if degrees == 0.0:
        return block
    return ndimage.rotate(
        block, degrees, axes=(1, 2), reshape=False, order=1, mode="constant", cval=0.0
    )


@torch.no_grad()
def score(models, folds, X, y, device):
    z = np.zeros(len(y))
    for (_, va), m in zip(folds, models):
        out = []
        for i in range(0, len(va), 64):
            xb = torch.from_numpy(X[va[i : i + 64]]).unsqueeze(1).to(device)
            out.append((0.5 * (m(xb) + m(torch.flip(xb, dims=[2])))).cpu().numpy())
        z[va] = np.concatenate(out)
    return z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="slab_deepblk")
    ap.add_argument("--angles", default="0,3,6,10,15")
    ap.add_argument("--reregister", action="store_true",
                    help="Re-run translation registration after rotating, which is what "
                         "inference would do. Off shows the raw sensitivity.")
    args = ap.parse_args()
    angles = [float(a) for a in args.angles.split(",")]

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

    models = []
    for k in range(1, len(folds) + 1):
        m = SlabNet(**ARCH)
        m.load_state_dict(
            torch.load(DATA_DIR / f"{args.tag}_fold{k}_seed0.pt", map_location=device,
                       weights_only=True)
        )
        models.append(m.to(device).eval())

    template = None
    if args.reregister:
        from dat.register import load_template

        template = load_template(REPO / "rois_reg.npz")

    print(f"{args.tag}  reregister={args.reregister}  device={device}\n")
    print(f"{'rotation':>9s}  {'log loss':>9s}  {'auc':>8s}  {'delta ll':>9s}")
    base = None
    for deg in angles:
        rows = []
        for start in range(0, cache.shape[0], 64):
            block = np.asarray(cache[start : start + 64], dtype=np.float32)
            block = rotate_batch(block, deg)
            if template is not None:
                from dat.register import register_to_template

                block = np.stack([register_to_template(v, template)[0] for v in block])
            rows.extend(make_slab(v, rois, axis=2, slices=SLAB_SLICES, size=SLAB_SIZE)
                        for v in block)
        X = np.stack(rows)
        s = report(y, 1.0 / (1.0 + np.exp(-score(models, folds, X, y, device))))
        base = s["log_loss"] if base is None else base
        print(f"{deg:8.1f}d  {s['log_loss']:9.4f}  {s['auc']:8.4f}  "
              f"{s['log_loss'] - base:+9.4f}", flush=True)


if __name__ == "__main__":
    main()
