"""Striatal feature extraction from DaT SPECT volumes on the common grid.

This is the classical baseline. Clinicians read DaT scans by comparing tracer
uptake in the striatum against a non-specific background region, summarised as
the specific binding ratio:

    SBR = (region_mean - reference_mean) / reference_mean

A normal scan shows high, symmetric SBR in both striata. Parkinsonian scans
show reduced uptake, typically worse in the putamen than the caudate and often
asymmetric between hemispheres. The discriminative features follow directly:

  - SBR per compartment per hemisphere
  - putamen-to-caudate ratio per hemisphere
  - left/right asymmetry
  - the worse side, since disease often starts unilaterally

Every feature is a ratio computed within a single volume, which is what makes
this robust to the wide variation in absolute counts across the ten centers,
and compliant with the rule that test samples be scored independently.

Input is a volume already on the common grid (see resample.py). Regions come
from an asset built by scripts/build_rois.py and shipped in the submission zip,
so training and inference use byte-identical masks.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

COMPARTMENTS = ("caudate_left", "caudate_right", "putamen_left", "putamen_right")

# The asset sits in a different place in the repo than in the submission zip
# (where build_submission.py vendors the package to dat/ and the asset to
# assets/, both at the archive root). Check both rather than making inference
# depend on repo layout.
_PKG = Path(__file__).resolve().parent
_ROI_CANDIDATES = (
    _PKG.parent.parent / "submission" / "assets" / "rois.npz",  # repo checkout
    _PKG.parent / "assets" / "rois.npz",  # submission zip
)


def find_roi_asset() -> Path:
    for candidate in _ROI_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No ROI asset found. Looked in: "
        + ", ".join(str(c) for c in _ROI_CANDIDATES)
        + ". Run scripts/build_rois.py to create it."
    )


@lru_cache(maxsize=4)
def load_rois(path: str | None = None) -> dict[str, np.ndarray]:
    """Load ROI masks, cached so repeated calls during a sweep are free."""
    roi_path = Path(path) if path else find_roi_asset()
    if not roi_path.exists():
        raise FileNotFoundError(
            f"No ROI asset at {roi_path}. Run scripts/build_rois.py first."
        )
    with np.load(roi_path) as data:
        return {k: data[k] for k in data.files if k != "template"}


def specific_binding_ratios(volume: np.ndarray, rois: dict[str, np.ndarray]) -> dict[str, float]:
    """Compute SBR for each striatal compartment against the reference region."""
    reference = float(volume[rois["reference"]].mean())
    if reference <= 0:
        # Degenerate scan. Return neutral values rather than dividing by zero;
        # the caller decides what to do with a row of zeros.
        return {f"sbr_{name}": 0.0 for name in COMPARTMENTS}
    return {
        f"sbr_{name}": float(volume[rois[name]].mean() - reference) / reference
        for name in COMPARTMENTS
    }


def derived(sbr: dict[str, float]) -> dict[str, float]:
    """Ratios and asymmetries built from the raw SBRs."""
    cl, cr = sbr["sbr_caudate_left"], sbr["sbr_caudate_right"]
    pl, pr = sbr["sbr_putamen_left"], sbr["sbr_putamen_right"]

    def contrast(a: float, b: float) -> float:
        """Normalized difference, bounded in [-1, 1].

        Used instead of the plain ratio a/b. Both express "how does a compare
        to b", but a ratio of specific binding ratios has a denominator that
        genuinely approaches zero: SBR is background-subtracted, and on a
        severely degenerated scan caudate uptake approaches the reference
        region (14 training scans actually fall below it, giving a negative
        denominator and a sign flip).

        The damage was measurable. Scoring a scan and its mirror image, which
        should agree closely, the old putamen_caudate_left correlated at 0.217
        between the two views against >0.93 for every other feature, and ranged
        over [-22.5, +80.5]. A handful of near-zero denominators dominated it.
        The bounded form correlates at 0.988 while retaining the signal
        (univariate AUC 0.563 vs 0.571 for the ratio).
        """
        denom = abs(a) + abs(b)
        return 0.0 if denom < 1e-6 else (a - b) / denom

    def asymmetry(a: float, b: float) -> float:
        denom = abs(a) + abs(b)
        return 0.0 if denom < 1e-6 else abs(a - b) / (denom / 2)

    return {
        # Putamen degenerates before caudate, so this goes more negative in
        # disease even when overall uptake is still within a normal range.
        "putamen_caudate_left": contrast(pl, cl),
        "putamen_caudate_right": contrast(pr, cr),
        "caudate_asymmetry": asymmetry(cl, cr),
        "putamen_asymmetry": asymmetry(pl, pr),
        # Disease frequently starts on one side, so the worse hemisphere is
        # more informative than the average of the two.
        "putamen_min": min(pl, pr),
        "putamen_max": max(pl, pr),
        "caudate_min": min(cl, cr),
        "striatum_mean": float(np.mean([cl, cr, pl, pr])),
        "striatum_min": float(np.min([cl, cr, pl, pr])),
    }


def shape_features(volume: np.ndarray, rois: dict[str, np.ndarray]) -> dict[str, float]:
    """Descriptors of how uptake is distributed, not just how much there is.

    A healthy striatum reads as an elongated comma; a degenerating one shrinks
    toward a compact period, losing the posterior tail first. Intensity alone
    partly misses that, so add a few cheap distribution statistics inside a
    dilated striatal box.
    """
    out: dict[str, float] = {}
    reference = float(volume[rois["reference"]].mean())
    scale = reference if reference > 0 else 1.0

    for side in ("left", "right"):
        mask = rois[f"caudate_{side}"] | rois[f"putamen_{side}"]
        vals = volume[mask] / scale
        if vals.size == 0:
            continue
        peak = float(vals.max())
        out[f"peak_{side}"] = peak
        # Fraction of the region at high uptake: shrinks as the blob contracts.
        out[f"hot_fraction_{side}"] = float((vals >= 0.75 * peak).mean()) if peak > 0 else 0.0
        # Spread of uptake within the region.
        out[f"dispersion_{side}"] = float(vals.std() / vals.mean()) if vals.mean() > 0 else 0.0

    if "peak_left" in out and "peak_right" in out:
        pl, pr = out["peak_left"], out["peak_right"]
        out["peak_asymmetry"] = abs(pl - pr) / max((abs(pl) + abs(pr)) / 2, 1e-6)
        out["peak_min"] = min(pl, pr)

    return out


def extract(volume: np.ndarray, rois: dict[str, np.ndarray] | None = None) -> dict[str, float]:
    """Full feature dict for one resampled volume."""
    rois = rois if rois is not None else load_rois()
    sbr = specific_binding_ratios(volume, rois)
    return {**sbr, **derived(sbr), **shape_features(volume, rois)}
