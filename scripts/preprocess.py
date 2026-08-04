"""Resample every scan onto the common grid once and cache the result.

Preprocessing is the expensive part of this pipeline (decompressing and
interpolating ~1400 volumes), and it is entirely deterministic, so it should
happen once rather than inside every training epoch or CV fold.

Writes two files next to the data:
    cache_{tag}.npy   float32 array, shape (N, *TARGET_SHAPE)
    cache_{tag}.csv   uid per row, in the same order as the array

The array is written via a memmap so peak memory stays flat regardless of N.
Load it back with np.load(..., mmap_mode="r") to keep it off the heap during
training too.

Usage:
    python scripts/preprocess.py                # training set
    python scripts/preprocess.py --tag smoke    # a different niftis dir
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

from dat.resample import TARGET_SHAPE, normalize, resample_volume  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DAT_DATA_DIR", "data"))
    ap.add_argument("--tag", default="train", help="Cache filename suffix.")
    ap.add_argument("--niftis", default="niftis", help="Subdirectory of scans.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    nifti_dir = data_dir / args.niftis
    paths = sorted(nifti_dir.glob("*.nii.gz"))
    if not paths:
        raise SystemExit(f"No volumes in {nifti_dir}")

    arr_path = data_dir / f"cache_{args.tag}.npy"
    idx_path = data_dir / f"cache_{args.tag}.csv"

    n = len(paths)
    print(f"Resampling {n} volumes -> {arr_path} {(n, *TARGET_SHAPE)}")

    arr = np.lib.format.open_memmap(
        arr_path, mode="w+", dtype=np.float32, shape=(n, *TARGET_SHAPE)
    )

    uids: list[str] = []
    failures: list[str] = []
    start = time.time()

    for i, path in enumerate(paths):
        uid = path.name.split(".")[0]
        uids.append(uid)
        try:
            res = resample_volume(path)
            arr[i] = normalize(res.data)
        except Exception as exc:
            # Record and leave the row as zeros rather than aborting a 20 minute
            # job over one bad file.
            failures.append(uid)
            print(f"  FAILED {uid}: {exc}")
        if (i + 1) % 100 == 0:
            rate = (i + 1) / (time.time() - start)
            eta = (n - i - 1) / rate
            print(f"  {i + 1}/{n}  {rate:.1f}/s  eta {eta / 60:.1f}min")

    arr.flush()
    pd.DataFrame({"uid": uids}).to_csv(idx_path, index=False)

    elapsed = (time.time() - start) / 60
    print(f"Done in {elapsed:.1f}min. Wrote {arr_path} and {idx_path}")
    if failures:
        print(f"{len(failures)} failures: {failures}")


if __name__ == "__main__":
    main()
