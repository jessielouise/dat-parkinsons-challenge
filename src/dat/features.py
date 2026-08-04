"""Striatal feature extraction from DaT SPECT volumes.

This is the heart of the classical baseline. Clinicians read DaT scans by
comparing tracer uptake in the striatum (caudate and putamen) against a
non-specific background region such as the occipital cortex. The standard
summary is the specific binding ratio:

    SBR = (mean_uptake_in_region - mean_uptake_in_background) / mean_uptake_in_background

A normal scan shows high, symmetric SBR in both putamina. Parkinsonian scans
show reduced putaminal uptake, often asymmetric, with the caudate relatively
spared. So the discriminative features are roughly:

  - SBR per region per hemisphere (caudate L/R, putamen L/R)
  - putamen-to-caudate ratio per hemisphere
  - asymmetry index between hemispheres
  - shape descriptors of the thresholded striatal blob

None of this needs a GPU.

CONFIRMED FROM EDA (smoke test bundle): volumes are NOT on a common grid.
Shape, voxel spacing, and slice count all vary per scan, e.g. 128x128x45 at
1.5mm isotropic-ish up to 256^3 at 2.46mm. Orientation is consistently RAS
though, so no flips/transposes needed, only resampling. This means region
definitions cannot be a fixed voxel mask: either register each volume to a
template (e.g. MNI, or a striatal atlas built for DaT-SPECT) before measuring
regions, or resample every volume to a common isotropic grid first and use a
mask defined on that grid. Registration is the more standard approach for
SPECT quantification and worth doing properly rather than approximating.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np


@dataclass
class StriatalFeatures:
    """One row of the feature table, per scan."""

    sbr_caudate_left: float
    sbr_caudate_right: float
    sbr_putamen_left: float
    sbr_putamen_right: float

    def derived(self) -> dict[str, float]:
        """Ratios and asymmetries built from the raw SBRs."""
        cl, cr = self.sbr_caudate_left, self.sbr_caudate_right
        pl, pr = self.sbr_putamen_left, self.sbr_putamen_right

        def asym(a: float, b: float) -> float:
            denom = abs(a) + abs(b)
            return 0.0 if denom == 0 else abs(a - b) / (denom / 2)

        return {
            "putamen_caudate_ratio_left": pl / cl if cl else np.nan,
            "putamen_caudate_ratio_right": pr / cr if cr else np.nan,
            "caudate_asymmetry": asym(cl, cr),
            "putamen_asymmetry": asym(pl, pr),
            "putamen_min": min(pl, pr),
            "striatum_mean": float(np.mean([cl, cr, pl, pr])),
        }

    def to_dict(self) -> dict[str, float]:
        return {**asdict(self), **self.derived()}


def load_volume(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a NIfTI volume, returning (data, affine).

    Kept as a single chokepoint so that any orientation or spacing correction
    applies identically at train and inference time.
    """
    import nibabel as nib

    img = nib.load(str(path))
    return np.asarray(img.dataobj, dtype=np.float32), img.affine


def normalize_intensity(volume: np.ndarray, background: float) -> np.ndarray:
    """Scale by the non-specific background so scans are comparable across centers.

    Absolute SPECT counts depend on injected dose, scanner, and acquisition
    time, all of which vary across the ten contributing hospitals. Ratio-based
    normalization is what makes cross-center comparison meaningful.
    """
    if background <= 0:
        raise ValueError("Background uptake must be positive.")
    return volume / background


def estimate_background(volume: np.ndarray) -> float:
    """Estimate non-specific binding.

    TODO: replace this placeholder with an occipital reference region once the
    volume orientation is known. The placeholder uses a robust low percentile of
    in-brain voxels, which is crude but center-stable enough to sanity check the
    rest of the pipeline.
    """
    brain = volume[volume > np.percentile(volume, 50)]
    return float(np.percentile(brain, 25))


def extract(path: Path) -> StriatalFeatures:
    """Extract striatal features from one scan. Not yet implemented."""
    raise NotImplementedError(
        "Needs region definitions. Run EDA first to determine whether the "
        "released volumes are spatially normalized to a template."
    )
