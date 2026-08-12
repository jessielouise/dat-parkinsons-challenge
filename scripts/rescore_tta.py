"""Re-score saved slab fold-models under a different test-time augmentation.

Retraining to compare an inference-time change does not work here, and finding
that out cost a false positive. Training is not bit-reproducible: cuDNN's
convolution backward picks nondeterministic kernels, so the same seed on the
same data gives different weights. A freshly trained `--tta geom` slab appeared
to gain 0.0122 log loss over the shipped one; re-scoring the shipped weights
under both TTA modes put the real effect at 0.0061, and the other half was seed
noise, which on this slab is worth about 0.002.

So an inference-time change is measured here -- same weights, same folds, same
data, one thing different -- and the resulting `*_oof.csv` drops straight into
scripts/blend_variant.py to answer the question that actually decides it.

Usage:
    python scripts/rescore_tta.py --tag slab_deepblk --tta geom --out slab_dbgeom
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

from dat.features import load_rois  # noqa: E402
from dat.slab import SLAB_SIZE, SLAB_SLICES, SlabNet, make_slab, tta_logits  # noqa: E402
from dat.validation import grouped_folds, infer_center, report  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="slab_deepblk", help="Whose saved fold weights to re-score.")
    ap.add_argument("--tta", default="geom", choices=("none", "mirror", "geom"))
    ap.add_argument("--out", required=True, help="Writes <out>_oof.csv into the data directory.")
    ap.add_argument("--widths", default="16,32,64")
    ap.add_argument("--blocks", default="2,2,3", help="Defaults to the shipped 2/2/3.")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--slices", type=int, default=SLAB_SLICES)
    ap.add_argument("--size", type=int, default=SLAB_SIZE)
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
    # The same fold partition the weights were fitted under. Scoring a model
    # against anything but its own held-out center would leak.
    folds = list(grouped_folds(pd.Series(y), infer_center(geometry)))
    rois = load_rois(REPO / "rois_reg.npz")
    cache = np.load(DATA_DIR / "cache_train_reg.npy", mmap_mode="r")

    print("Building native slabs...", flush=True)
    X = np.stack(
        [
            make_slab(v, rois, axis=2, slices=args.slices, size=args.size)
            for start in range(0, cache.shape[0], 64)
            for v in np.asarray(cache[start : start + 64], dtype=np.float32)
        ]
    )

    z = np.zeros(len(y))
    for k, (_, va) in enumerate(folds, start=1):
        m = SlabNet(**arch)
        m.load_state_dict(
            torch.load(
                DATA_DIR / f"{args.tag}_fold{k}_seed0.pt", map_location=device, weights_only=True
            )
        )
        m.to(device).eval()
        with torch.no_grad():
            out = []
            for i in range(0, len(va), 64):
                xb = torch.from_numpy(X[va[i : i + 64]]).unsqueeze(1).to(device)
                out.append(tta_logits(m, xb, mode=args.tta).cpu().numpy())
        z[va] = np.concatenate(out)

    s = report(y, 1.0 / (1.0 + np.exp(-z)))
    print(f"{args.tag} @ tta={args.tta}: log_loss={s['log_loss']:.4f} auc={s['auc']:.4f}")
    pd.DataFrame({"uid": uids, "logit": z}).to_csv(DATA_DIR / f"{args.out}_oof.csv", index=False)
    print(f"Wrote {args.out}_oof.csv")


if __name__ == "__main__":
    main()
