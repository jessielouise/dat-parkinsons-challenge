"""Sweep every training volume's header into a metadata table.

Reads only NIfTI headers, not voxel data, so this is fast even over ~1400
compressed volumes. The output feeds two things:

  1. Choosing a common grid for resampling (see src/dat/resample.py).
  2. Recovering the acquisition center. The competition says the data comes
     from ten hospitals but ships no center column, and validation.py needs
     groups to hold out. Scanner geometry is a strong proxy: voxel spacing and
     matrix size are properties of the scanner and its reconstruction protocol,
     so scans sharing an exact (shape, zooms) signature almost certainly share
     a scanner.

Writes to $DAT_DATA_DIR/geometry.csv. Derived from competition data, so it
lives on the data drive and never in the repo.

Usage:
    python scripts/scan_geometry.py
"""

from __future__ import annotations

import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))
NIFTI_DIR = DATA_DIR / "niftis"
OUT = DATA_DIR / "geometry.csv"


def scan_one(path: Path) -> dict:
    img = nib.load(str(path))
    hdr = img.header
    zooms = tuple(float(z) for z in hdr.get_zooms()[:3])
    shape = tuple(int(s) for s in img.shape[:3])
    affine = img.affine

    return {
        "uid": path.name.split(".")[0],
        "shape_x": shape[0],
        "shape_y": shape[1],
        "shape_z": shape[2],
        "zoom_x": zooms[0],
        "zoom_y": zooms[1],
        "zoom_z": zooms[2],
        "orientation": "".join(nib.aff2axcodes(affine)),
        "dtype": str(hdr.get_data_dtype()),
        # Physical extent of the field of view in mm, which is more comparable
        # across protocols than either shape or spacing alone.
        "fov_x": shape[0] * zooms[0],
        "fov_y": shape[1] * zooms[1],
        "fov_z": shape[2] * zooms[2],
        # Rotation magnitude relative to axis-aligned. Nonzero means the volume
        # is stored obliquely and resampling must go through the affine rather
        # than a naive zoom.
        "oblique": float(
            np.abs(affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0) - np.eye(3)).max()
        ),
    }


def main() -> None:
    paths = sorted(NIFTI_DIR.glob("*.nii.gz"))
    if not paths:
        raise SystemExit(f"No volumes found in {NIFTI_DIR}. Is DAT_DATA_DIR set?")

    rows = []
    for i, p in enumerate(paths, start=1):
        try:
            rows.append(scan_one(p))
        except Exception as exc:
            print(f"  FAILED {p.name}: {exc}")
        if i % 200 == 0:
            print(f"  {i}/{len(paths)}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} rows to {OUT}")


if __name__ == "__main__":
    main()
