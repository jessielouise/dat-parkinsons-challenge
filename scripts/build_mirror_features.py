"""Extract features from the mirrored view of every cached scan.

Writes features_mirror.csv alongside features.csv, with identical columns and
row order, already mapped back into the original anatomical frame by
dat.mirror.swap_sides. Downstream code can therefore treat the two files as two
independent measurements of the same scans and either average them (test-time
augmentation) or stack them (training augmentation).

Usage:
    python scripts/build_mirror_features.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dat.features import load_rois  # noqa: E402
from dat.mirror import mirrored_features  # noqa: E402
from dat.register import load_template  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DAT_DATA_DIR", "data"))
    ap.add_argument("--cache", default="cache_train_reg.npy")
    ap.add_argument("--uids", default="cache_train.csv")
    ap.add_argument("--out", default="features_mirror.csv")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    X = np.load(data_dir / args.cache, mmap_mode="r")
    uids = pd.read_csv(data_dir / args.uids)["uid"]

    rois = load_rois()
    template = load_template()

    rows = []
    start = time.time()
    for i in range(X.shape[0]):
        rows.append(mirrored_features(np.asarray(X[i], dtype=np.float32), rois, template))
        if (i + 1) % 300 == 0:
            print(f"  {i + 1}/{X.shape[0]}  {time.time() - start:.0f}s", flush=True)

    feats = pd.DataFrame(rows)
    feats.insert(0, "uid", uids.values)
    out = data_dir / args.out
    feats.to_csv(out, index=False)
    print(f"Wrote {out} {feats.shape}")


if __name__ == "__main__":
    main()
