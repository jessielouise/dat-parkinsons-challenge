"""A second, finer view of the striatum only.

The 2mm/96^3 grid spans 192mm, enough to contain a whole head. The striatum is
about 50mm across and sits in the middle of it, so the overwhelming majority of
those 884k voxels are skull, background, and air. A convolutional net spends
capacity on all of them.

This module produces a 1.5mm/64^3 grid instead: a 96mm cube centred on the
striatum. That is 262k voxels -- less than a third as many, so it trains
*faster* -- while sampling the region that carries the signal at 1.33x the
linear detail.

Two design points worth stating, because both are easy to get wrong.

Resolution has to come from the original voxels. Cropping or upsampling the
existing 2mm cache would produce a 1.5mm array containing no more information
than the 2mm one did. So this resamples from the source NIfTI, using the coarse
pass only to decide *where* to put the fine grid.

1.5mm rather than 1mm is a deliberate ceiling. Native in-plane spacing across
the dataset runs 1.47mm to 4.42mm, and a large share of scans sit near 3.9mm.
Resampling those to 1mm would manufacture detail that was never acquired --
the array gets bigger, the information does not. 1.5mm is about the finest
native spacing present, which is the honest limit.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from .register import estimate_shift
from .resample import (
    TARGET_SHAPE,
    TARGET_SPACING,
    intensity_anchor,
    normalize,
    sample_grid,
)

# 96mm cube at 1.5mm. Comfortably contains both striata plus margin for
# residual registration error, without reaching the skull.
HR_SPACING = 1.5
HR_SHAPE = (64, 64, 64)


def refined_centre(
    data: np.ndarray,
    affine: np.ndarray,
    template: np.ndarray,
    spacing: float = TARGET_SPACING,
    shape: tuple[int, int, int] = TARGET_SHAPE,
) -> np.ndarray:
    """World coordinate of the striatum after coarse registration.

    The coarse pass reports a correction in grid voxels, applied to the volume
    as ndimage.shift(volume, s). Shifting the *contents* by +s is equivalent to
    moving the sampling grid by -s voxels, so the corrected centre in world
    coordinates is

        anchor_world - s * spacing

    with the sign following from aligned[i] = volume[i - s]. Getting this
    backwards produces a grid displaced by twice the intended amount, which
    looks plausible on a single scan and is only obvious in aggregate -- so it
    is checked by scripts/build_highres_cache.py, which reports the residual
    shift of the fine grid against the template.
    """
    anchor = intensity_anchor(data, affine)
    coarse = normalize(sample_grid(data, affine, anchor, spacing, shape))
    shift = estimate_shift(coarse, template)
    return anchor - shift * spacing


def highres_volume(
    path: Path,
    template: np.ndarray,
    spacing: float = HR_SPACING,
    shape: tuple[int, int, int] = HR_SHAPE,
) -> np.ndarray:
    """Load a scan and return the fine striatal grid, intensity-normalized.

    One load of the source, two grid samplings of it: the coarse one to locate
    the striatum, the fine one to image it.
    """
    # Shared with resample_volume so both entry points tolerate the same
    # inputs. Loading independently here is what left a 4D scan falling back to
    # the classical model even after resample_volume learned to handle it.
    from dat.resample import load_scan

    img, data = load_scan(path)
    centre = refined_centre(data, img.affine, template)
    return normalize(sample_grid(data, img.affine, centre, spacing, shape))
