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


def _weighted_centroid(weights: np.ndarray) -> np.ndarray:
    """Centroid of a non-negative weight volume, via marginal sums.

    Reducing to one 1D marginal per axis keeps this a couple of linear passes
    over the array with no large temporaries. The obvious implementation
    (nonzero() then a coordinate array) materializes a 3xN float64 index array
    and was measured at 1.8s on a 256^3 volume, which dominated the whole
    preprocessing job.
    """
    total = weights.sum(dtype=np.float64)
    if total <= 0:
        return (np.array(weights.shape, dtype=np.float64) - 1) / 2.0

    centroid = np.empty(3, dtype=np.float64)
    for axis in range(3):
        other = tuple(i for i in range(3) if i != axis)
        marginal = weights.sum(axis=other, dtype=np.float64)
        centroid[axis] = (marginal * np.arange(marginal.size)).sum() / total
    return centroid


def _fast_percentile(data: np.ndarray, q: float, max_samples: int = 2_000_000) -> float:
    """Percentile estimated on a strided subsample when the array is large.

    A percentile is a distributional statistic, so a few million voxels give an
    estimate far more precise than anything downstream can notice, at a
    fraction of the cost of partitioning 16.7M elements.
    """
    if data.size > max_samples:
        stride = int(np.ceil((data.size / max_samples) ** (1 / 3)))
        data = data[::stride, ::stride, ::stride]
    return float(np.percentile(data, q))


def intensity_anchor(data: np.ndarray, affine: np.ndarray, percentile: float = ANCHOR_PERCENTILE) -> np.ndarray:
    """World coordinate of the intensity-weighted centroid of the brightest voxels.

    Uses the source affine so that obliquity and spacing are accounted for: the
    anchor is a physical location, not a voxel index.
    """
    thresh = _fast_percentile(data, percentile)
    # Weight by intensity above threshold rather than masking then indexing,
    # which keeps everything as whole-array arithmetic.
    weights = np.where(data >= thresh, data, 0.0)
    centroid_vox = _weighted_centroid(weights)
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


def sample_grid(
    data: np.ndarray,
    affine: np.ndarray,
    center_world: np.ndarray,
    spacing: float,
    shape: tuple[int, int, int],
    order: int = 1,
) -> np.ndarray:
    """Sample source voxels onto an axis-aligned grid centred on a world point.

    Split out from resample_volume so a second, finer grid can be placed at a
    centre computed elsewhere -- specifically the registration-corrected
    striatal centre, which is only known after a first pass at coarse
    resolution. Interpolating the already-resampled coarse volume instead would
    add no detail: resolution has to come from the original voxels.
    """
    tgt = target_affine(center_world, spacing, shape)
    # Map target voxel -> world -> source voxel in one matrix.
    vox2vox = np.linalg.inv(affine) @ tgt
    out = ndimage.affine_transform(
        data,
        matrix=vox2vox[:3, :3],
        offset=vox2vox[:3, 3],
        output_shape=shape,
        order=order,
        mode="constant",
        cval=0.0,
    )
    return out.astype(np.float32)


def load_scan(path: Path):
    """Load a NIfTI and normalise the two things unfamiliar sites vary.

    Every scan this pipeline has ever seen came from the same seven scanners it
    was built around, so the shapes and value ranges it tolerates were never
    really tested. `scripts/fuzz_pipeline.py` tests them, and found two inputs
    that a genuinely different centre could plausibly send.

    Both matter more than their rarity suggests. A scan that raises is scored at
    the training prior, costing ~0.70 log loss against a typical ~0.27, and
    every such scan receives an identical probability, so it depresses AUROC
    through ties as well. A deterministic failure of that kind would present
    exactly as the constant CV-to-board gap we measure.

    Used by both entry points -- `resample_volume` here and `highres_volume` in
    dat.highres -- because they load the file independently, and a guard on one
    only sent the scan down the classical fallback instead of fixing it.

      - **A trailing volume axis.** SPECT and PET reconstructions very commonly
        carry a singleton 4th dimension, and nothing in our data does, so this
        raised and the scan was lost. Only axes beyond the third are squeezed,
        so a genuinely multi-frame series still fails loudly rather than being
        silently reduced to its first frame.
      - **Non-finite voxels.** One inf moved the final probability by 0.80 while
        the pipeline reported complete success, because it propagates through
        the centroid and the percentile into every downstream feature. A
        silently wrong answer is worse than a raised one: the graduated fallback
        in main.py catches the second and nothing catches the first.
    """
    img = nib.load(str(path))
    data = np.asarray(img.dataobj, dtype=np.float32)

    if data.ndim > 3:
        data = data.reshape(data.shape[:3] + (-1,))
        if data.shape[3] != 1:
            raise ValueError(f"expected one volume, got {data.shape[3]}")
        data = data[..., 0]

    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    return img, data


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
    img, data = load_scan(path)

    anchor = intensity_anchor(data, img.affine)
    out = sample_grid(data, img.affine, anchor, spacing, shape, order=order)

    return Resampled(
        data=out,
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
    # Subsample before selecting positives: boolean-indexing the full array
    # copies millions of voxels and was the second hot spot in preprocessing.
    sample = data
    if sample.size > 2_000_000:
        stride = int(np.ceil((sample.size / 2_000_000) ** (1 / 3)))
        sample = sample[::stride, ::stride, ::stride]
    positive = sample[sample > 0]
    if positive.size == 0:
        return data
    ref = float(np.percentile(positive, percentile))
    if ref <= 0:
        return data
    return data / ref
