"""Build the fine striatal cache (1.5mm, 64^3) from the source volumes.

Two stages, both writing to the data directory in the same row order as
cache_{tag}.csv so every cache lines up with features.csv without a join:

    cache_{tag}_hr.npy      placed from the coarse pass
    cache_{tag}_hr_reg.npy  after groupwise refinement -- TRAIN ON THIS ONE

The refinement is not optional polish. Placement inherited from the coarse pass
is only as precise as that pass, and z is the weakest axis in this dataset:
native slice spacing runs out to 4.42mm, so the coarse template is blurred
along z and aligns loosely there. Measured on a 24-scan sample, residual
misalignment was 0.75 / 1.39 / 4.26 voxels in x / y / z -- the fine grid would
have inherited a z error larger than the resolution gain it exists to provide.

The before/after residuals are reported because a sign error in
dat.highres.refined_centre would displace every grid by twice the intended
amount, which looks entirely reasonable scan by scan and is only visible in
aggregate. (The sign was checked empirically: minus gives mean residual 2.14
and a template peak of 0.943, plus gives 3.77 and 0.686.)

Usage:
    python scripts/build_highres_cache.py
    python scripts/build_highres_cache.py --tag smoke --niftis niftis
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dat.highres import HR_SHAPE, HR_SPACING, highres_volume  # noqa: E402
from dat.register import estimate_shift, load_template  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DAT_DATA_DIR", "data"))
    ap.add_argument("--tag", default="train")
    ap.add_argument("--niftis", default="niftis")
    ap.add_argument("--check", type=int, default=200, help="Volumes to verify placement on.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    nifti_dir = data_dir / args.niftis
    index = data_dir / f"cache_{args.tag}.csv"

    if index.exists():
        # Reuse the existing row order so this cache lines up with the coarse
        # one and with features.csv without any join.
        uids = pd.read_csv(index)["uid"].tolist()
    else:
        uids = sorted(p.name.split(".")[0] for p in nifti_dir.glob("*.nii.gz"))
        pd.DataFrame({"uid": uids}).to_csv(index, index=False)

    template = load_template()
    out_path = data_dir / f"cache_{args.tag}_hr.npy"
    arr = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float32, shape=(len(uids), *HR_SHAPE)
    )

    print(f"{len(uids)} volumes -> {out_path}  ({HR_SPACING}mm, {HR_SHAPE})")
    failures: list[str] = []
    start = time.time()

    for i, uid in enumerate(uids):
        try:
            arr[i] = highres_volume(nifti_dir / f"{uid}.nii.gz", template)
        except Exception as exc:
            failures.append(uid)
            print(f"  FAILED {uid}: {exc}")
        if (i + 1) % 200 == 0:
            rate = (i + 1) / (time.time() - start)
            print(f"  {i + 1}/{len(uids)}  {rate:.1f}/s  eta {(len(uids) - i - 1) / rate / 60:.1f}min",
                  flush=True)

    arr.flush()
    print(f"Wrote {out_path} in {(time.time() - start) / 60:.1f}min")
    if failures:
        print(f"{len(failures)} failures: {failures}")

    def mean_of(stack) -> np.ndarray:
        acc = np.zeros(HR_SHAPE, dtype=np.float64)
        for j in range(0, len(uids), 100):
            acc += np.asarray(stack[j : j + 100], dtype=np.float64).sum(axis=0)
        return (acc / len(uids)).astype(np.float32)

    def residual(stack, mean, n) -> np.ndarray:
        return np.array([estimate_shift(np.asarray(stack[j]), mean, max_shift=10) for j in range(n)])

    n = min(args.check, len(uids))
    mean = mean_of(arr)
    before = np.abs(residual(arr, mean, n))
    print(f"\nPlacement before refinement: mean |residual| per axis "
          f"{before.mean(axis=0).round(2)} voxels ({HR_SPACING}mm each)")

    # Groupwise refinement in the fine space, exactly as the coarse pipeline
    # does. It is needed here for a specific reason: the placement inherited
    # from the coarse pass is only as precise as the coarse pass itself, and z
    # is the weakest axis in this dataset -- native slice spacing runs out to
    # 4.42mm, so the coarse template is blurred along z and its z alignment is
    # correspondingly loose. Re-registering at 1.5mm recovers the precision the
    # finer grid is supposed to buy.
    refined_path = data_dir / f"cache_{args.tag}_hr_reg.npy"
    refined = np.lib.format.open_memmap(
        refined_path, mode="w+", dtype=np.float32, shape=(len(uids), *HR_SHAPE)
    )
    for rnd in (1, 2):
        tpl = mean.astype(np.float32)
        for i in range(len(uids)):
            # Always shift the ORIGINAL sampling, never the previous round's
            # output: re-interpolating compounds blur every round.
            vol = np.asarray(arr[i], dtype=np.float32)
            refined[i] = ndimage.shift(
                vol, estimate_shift(vol, tpl, max_shift=10), order=1, mode="constant", cval=0.0
            )
            if (i + 1) % 400 == 0:
                print(f"    round {rnd}: {i + 1}/{len(uids)}", flush=True)
        refined.flush()
        mean = mean_of(refined)
        print(f"  round {rnd}: fine template peak {mean.max():.4f}")

    after = np.abs(residual(refined, mean, n))
    print(f"\nPlacement after refinement:  mean |residual| per axis "
          f"{after.mean(axis=0).round(2)} voxels")
    print(f"  overall {before.mean():.2f} -> {after.mean():.2f}")
    np.save(data_dir / f"template_{args.tag}_hr.npy", mean)
    print(f"\nTrain on: {refined_path.name}")


if __name__ == "__main__":
    main()
