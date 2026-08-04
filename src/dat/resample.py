"""Bring every scan onto a single common grid.

Why this is mandatory rather than a nicety, from the geometry sweep over all
1362 training volumes (scripts/scan_geometry.py):

  - Voxel spacing ranges 1.37mm to 4.42mm, and 79 volumes are anisotropic.
  - Physical field of view ranges 176mm to 630mm, so in many scans the brain
    occupies a small part of a mostly empty field.
  - 449 volumes are stored obliquely (164 substantially so), meaning their
    voxel axes are rotated relative to world axes.
  - Affine origins are arbitrary scanner-table coordinates, NOT anatomically
    registered. The same anatomical point lands at wildly different world
    coordinates across scans, so world space is not a shared frame and cannot
    be used to align anything.

Orientation is the one thing that is already consistent: all 1362 volumes are
RAS, so no axis flips or transposes are needed.

The approach: resample onto an axis-aligned RAS grid at fixed isotropic
spacing, centered on an anchor derived from the image content itself. This
fixes spacing, straightens obliquity, and removes the arbitrary origin in a
single interpolation pass.

The anchor is the intensity-weighted centroid of the brightest voxels. For DaT
SPECT this is a well-behaved landmark precisely because of what the tracer
does: uptake is dominated by the striatum, so the high-intensity centroid sits
on the striatum in both normal and pathologic scans. It shifts somewhat in
pathologic scans as putaminal uptake drops, which is why the box is sized with
generous margin rather than tightly cropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

# Target grid. 2mm isotropic over a 192mm cube comfortably contains an adult
# brain plus margin for anchor drift, at a resolution matched to the median
# native spacing (2.46mm) so we are not inventing detail that is not there.
TARGET_SPACING = 2.0
TARGET_SHAPE = (96, 96, 96)

# Percentile defining "brightest voxels" for the anchor. High enough to isolate
# striatal uptake, low enough to average over enough voxels to be stable.
ANCHOR_PERCENTILE = 99.0


@dataclass
class Resampled:
    """A volume on the common grid, plus the provenance needed to debug it."""

    data: np.ndarray
    anchor_world: np.ndarray
    source_shape: tuple[int, ...]
    source_zooms: tuple[float, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape


def intensity_anchor(data: np.ndarray, affine: np.ndarray, percentile: float = ANCHOR_PERCENTILE) -> np.ndarray:
    """World coordinate of the intensity-weighted centroid of the brightest voxels.

    Uses the source affine so that obliquity and spacing are accounted for: the
    anchor is a physical location, not a voxel index.
    """
    thresh = np.percentile(data, percentile)
    mask = data >= thresh
    if not mask.any():
        # Degenerate volume (all one value). Fall back to the geometric center
        # so the pipeline produces something rather than dying.
        centroid_vox = (np.array(data.shape) - 1) / 2.0
    else:
        idx = np.array(np.nonzero(mask), dtype=np.float64)
        weights = data[mask].astype(np.float64)
        centroid_vox = (idx * weights).sum(axis=1) / weights.sum()
    return nib.affines.apply_affine(affine, centroid_vox)


def target_affine(anchor_world: np.ndarray, spacing: float, shape: tuple[int, int, int]) -> np.ndarray:
    """Axis-aligned RAS affine whose grid center sits on the anchor.

    Axis-aligned by construction, which is what straightens the oblique
    volumes: resampling onto this grid rotates them into the common frame.
    """
    affine = np.eye(4)
    affine[:3, :3] = np.eye(3) * spacing
    # Place the grid so its center voxel maps to the anchor.
    affine[:3, 3] = anchor_world - spacing * (np.array(shape) - 1) / 2.0
    return affine


def resample_volume(
    path: Path,
    spacing: float = TARGET_SPACING,
    shape: tuple[int, int, int] = TARGET_SHAPE,
    order: int = 1,
) -> Resampled:
    """Load a scan and resample it onto the common grid.

    A single interpolation from source voxels to target voxels, composing the
    two affines rather than resampling twice. Linear interpolation (order=1) is
    appropriate for SPECT: the data is already smooth and low resolution, and
    higher-order splines would introduce ringing around the sharp striatal peak.
    """
    img = nib.load(str(path))
    data = np.asarray(img.dataobj, dtype=np.float32)

    anchor = intensity_anchor(data, img.affine)
    tgt = target_affine(anchor, spacing, shape)

    # Map target voxel -> world -> source voxel in one matrix.
    vox2vox = np.linalg.inv(img.affine) @ tgt

    out = ndimage.affine_transform(
        data,
        matrix=vox2vox[:3, :3],
        offset=vox2vox[:3, 3],
        output_shape=shape,
        order=order,
        mode="constant",
        cval=0.0,
    )

    return Resampled(
        data=out.astype(np.float32),
        anchor_world=anchor,
        source_shape=tuple(int(s) for s in data.shape),
        source_zooms=tuple(float(z) for z in img.header.get_zooms()[:3]),
    )


def normalize(data: np.ndarray, percentile: float = 99.5) -> np.ndarray:
    """Scale intensities so scans are comparable across centers.

    Absolute SPECT counts depend on injected dose, scanner sensitivity, and
    acquisition duration, none of which are comparable across the ten
    contributing hospitals. Dividing by a high percentile of in-brain signal
    puts every scan on a common scale without being thrown off by a single hot
    voxel the way a plain max would be.

    Note this is a whole-image normalization, applied per scan independently,
    so it is safe under the competition's rule that test samples be processed
    independently of one another.

    It might look as though dividing by a high percentile destroys the striatal
    signal, since striatal uptake is what dominates the bright end. It does not
    matter for the classical features: a specific binding ratio is a ratio of
    two regions within the same volume, so any global scale factor cancels top
    and bottom. What is lost is only the absolute count level, which is not
    comparable across centers anyway. The scaling exists to give a CNN inputs on
    a consistent range.
    """
    ref = np.percentile(data[data > 0], percentile) if (data > 0).any() else 0.0
    if ref <= 0:
        return data
    return data / ref
