"""Iteratively build a registered template and re-cache every scan against it.

Groupwise registration, the standard construction: take the current mean as a
reference, align every scan to it, rebuild the mean from the aligned scans, and
repeat. The mean sharpens each round as scans stop being averaged out of phase,
and a sharper reference in turn gives a better-determined correlation peak.

Two rounds is normally enough here because the first-pass anchor already puts
every scan within a few voxels; the script reports the mean absolute correction
per round so that convergence is observed rather than assumed.

Labels are never read. Striatal position is anatomy, not diagnosis, so the
template needs no labels -- and keeping them out means the alignment cannot
learn to place pathologic scans differently, which is the entire point.

Writes cache_train_reg.npy next to the input cache, leaving the original in
place so the two can be compared under identical CV.

Usage:
    python scripts/build_registered_cache.py
    python scripts/build_registered_cache.py --tag smoke --rounds 1
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dat.register import MAX_SHIFT, estimate_shift  # noqa: E402

from scipy import ndimage  # noqa: E402


def chunked_mean(X, indices=None) -> np.ndarray:
    """Mean over a memmapped stack without ever holding it in memory."""
    n = X.shape[0] if indices is None else len(indices)
    acc = np.zeros(X.shape[1:], dtype=np.float64)
    for start in range(0, n, 100):
        if indices is None:
            block = np.asarray(X[start : start + 100], dtype=np.float64)
        else:
            block = np.asarray(X[indices[start : start + 100]], dtype=np.float64)
        acc += block.sum(axis=0)
    return acc / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DAT_DATA_DIR", "data"))
    ap.add_argument("--tag", default="train")
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    src = data_dir / f"cache_{args.tag}.npy"
    dst = data_dir / f"cache_{args.tag}_reg.npy"
    tpl_path = data_dir / f"template_{args.tag}_reg.npy"

    X = np.load(src, mmap_mode="r")
    n = X.shape[0]
    print(f"{n} volumes from {src}, shape {X.shape[1:]}")

    template = chunked_mean(X)
    print("Round 0: template = mean of unregistered cache")

    out = np.lib.format.open_memmap(dst, mode="w+", dtype=np.float32, shape=X.shape)

    for rnd in range(1, args.rounds + 1):
        start = time.time()
        tpl32 = template.astype(np.float32)
        shifts = np.zeros((n, 3), dtype=np.float64)

        for i in range(n):
            # Always register the ORIGINAL volume, never the output of the
            # previous round. Re-interpolating an already-interpolated volume
            # compounds smoothing every round, blurring away exactly the
            # putaminal detail the features depend on.
            vol = np.asarray(X[i], dtype=np.float32)
            shift = estimate_shift(vol, tpl32)
            shifts[i] = shift
            out[i] = ndimage.shift(vol, shift, order=1, mode="constant", cval=0.0)
            if (i + 1) % 300 == 0:
                print(f"    {i + 1}/{n}", flush=True)

        out.flush()
        template = chunked_mean(out)

        mag = np.abs(shifts)
        clipped = int((mag.max(axis=1) >= MAX_SHIFT - 0.51).sum())
        print(
            f"Round {rnd}: mean |shift| = {mag.mean(axis=0).round(3)} vox, "
            f"max = {mag.max():.2f}, at search limit: {clipped}  "
            f"({time.time() - start:.0f}s)"
        )

    np.save(tpl_path, template.astype(np.float32))
    print(f"\nWrote {dst}")
    print(f"Wrote {tpl_path}")
    print("Sharpness check (higher = better aligned):")
    print(f"  unregistered template peak: {chunked_mean(X).max():.4f}")
    print(f"  registered   template peak: {template.max():.4f}")


if __name__ == "__main__":
    main()
