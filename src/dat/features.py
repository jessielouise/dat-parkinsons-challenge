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


# Voxel counts for the hottest-voxel averages, sized to healthy anatomy on the
# 2mm grid: a caudate is roughly 4000mm^3 and a putamen roughly 5000mm^3, which
# at 8mm^3 per voxel is about 500 and 625 voxels.
HOTTEST_COUNTS = {"caudate": 500, "putamen": 625}


def hottest_sbr(
    volume: np.ndarray,
    rois: dict[str, np.ndarray],
    counts: dict[str, int] | None = None,
) -> dict[str, float]:
    """Average the N hottest voxels inside each (oversized) mask.

    The point is to decouple feature quality from registration quality, which
    is the weakness every alignment fix so far has failed to remove: the
    single-template registration left a label-dependent shift, and building a
    severity-graded template bank on top of it doubled that bias instead of
    curing it.

    A plain mask average is only as good as the mask's placement -- shift the
    volume by a voxel or two and the average silently starts including skull or
    excluding putamen. Averaging a *fixed count* of the brightest voxels within
    a deliberately oversized mask does not care: the striatum stays inside the
    mask under any plausible misalignment, the same number of voxels is always
    averaged, and only *which* voxels change. The masks here are already much
    larger than the anatomy (caudate ~3500 voxels against ~500 of real caudate),
    so they are oversized in the required sense without further dilation.

    This is the construction used by the Hamburg group's validated pipeline,
    and unlike template matching it does not need a clean reference space -- it
    works by not needing one.
    """
    counts = counts or HOTTEST_COUNTS
    reference = float(volume[rois["reference"]].mean())
    scale = reference if reference > 0 else 1.0

    out: dict[str, float] = {}
    for region, n in counts.items():
        for side in ("left", "right"):
            vals = volume[rois[f"{region}_{side}"]]
            if vals.size == 0:
                continue
            k = min(n, vals.size)
            # partition is O(n) and enough: the mean of the top k does not
            # depend on their order among themselves.
            top = np.partition(vals, -k)[-k:]
            out[f"hot_{region}_{side}"] = float(top.mean()) / scale

    for region in counts:
        left, right = out.get(f"hot_{region}_left"), out.get(f"hot_{region}_right")
        if left is not None and right is not None:
            out[f"hot_{region}_asymmetry"] = abs(left - right) / max((abs(left) + abs(right)) / 2, 1e-6)
            out[f"hot_{region}_min"] = min(left, right)

    # Same bounded contrast as the SBR version, for the same reason: a raw
    # putamen:caudate ratio has a denominator that approaches zero exactly on
    # the degenerated scans where the feature matters most.
    for side in ("left", "right"):
        p, c = out.get(f"hot_putamen_{side}"), out.get(f"hot_caudate_{side}")
        if p is not None and c is not None:
            out[f"hot_pc_{side}"] = (p - c) / max(abs(p) + abs(c), 1e-6)
    return out


def morphology_features(volume: np.ndarray, rois: dict[str, np.ndarray]) -> dict[str, float]:
    """Geometry of the high-uptake blob: is it a comma or a period?

    The existing features measure how much tracer is present and where the peak
    sits. None of them measure the shape change that is the actual reported
    diagnostic sign -- a healthy striatum is an elongated comma, a degenerating
    one contracts toward a round period, losing the posterior putaminal tail
    first. hot_fraction and dispersion gesture at this; these measure it.

    Every quantity here is deliberately bounded and scale-free, because the one
    feature that ever had to be removed from this pipeline (the raw
    putamen:caudate ratio) failed for exactly the opposite reasons: it was
    unbounded, and its denominator approached zero on the degenerated scans
    where it mattered most. So:

      - the blob is defined by a threshold relative to that side's own peak,
        which makes it invariant to overall scan brightness;
      - elongation and flatness are ratios of principal axis lengths, bounded
        (0, 1] by construction;
      - sphericity uses the isoperimetric ratio, also bounded (0, 1], with the
        voxel size cancelling out of numerator and denominator.

    A degenerating striatum should show elongation rising toward 1 (comma
    collapsing to a round blob), sphericity rising, and blob volume falling.
    """
    out: dict[str, float] = {}

    for side in ("left", "right"):
        mask = rois[f"caudate_{side}"] | rois[f"putamen_{side}"]
        vals = volume[mask]
        if vals.size == 0 or vals.max() <= 0:
            continue

        # Threshold at half the side's own peak. Relative, so a dim scan and a
        # bright scan of the same anatomy give the same blob.
        region = np.where(mask, volume, 0.0)
        blob = region >= 0.5 * float(vals.max())
        n = int(blob.sum())
        # Degenerate blobs have no meaningful geometry; leaving the keys absent
        # lets the caller's fill handle it rather than inventing a shape.
        if n < 8:
            continue

        out[f"blob_volume_{side}"] = float(n) / float(mask.sum())

        # Isoperimetric sphericity. Surface area is the count of blob faces
        # exposed to non-blob, which for a voxel grid is the number of
        # disagreeing adjacent pairs along each axis. Voxel size cancels:
        # V = n*s^3 and A = f*s^2 leave pi^(1/3) (6n)^(2/3) / f.
        faces = 0
        for axis in range(3):
            faces += int(np.count_nonzero(np.diff(blob.astype(np.int8), axis=axis)))
            # Blob voxels on the volume boundary are exposed too.
            sl_lo = [slice(None)] * 3
            sl_hi = [slice(None)] * 3
            sl_lo[axis] = slice(0, 1)
            sl_hi[axis] = slice(-1, None)
            faces += int(blob[tuple(sl_lo)].sum() + blob[tuple(sl_hi)].sum())
        if faces > 0:
            out[f"sphericity_{side}"] = float(
                np.pi ** (1.0 / 3.0) * (6.0 * n) ** (2.0 / 3.0) / faces
            )

        # Principal axes of the intensity-weighted blob. Eigenvalues of the
        # coordinate covariance are the squared semi-axis lengths, so their
        # square-root ratios are axis-length ratios.
        coords = np.argwhere(blob).astype(np.float64)
        weights = region[blob].astype(np.float64)
        total = weights.sum()
        if total <= 0:
            continue
        centre = (coords * weights[:, None]).sum(axis=0) / total
        centred = coords - centre
        cov = (centred * weights[:, None]).T @ centred / total
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        if ev[0] > 1e-9:
            # 1.0 means round, small means cigar-shaped. The comma-to-period
            # collapse should push this upward.
            out[f"elongation_{side}"] = float(np.sqrt(max(ev[1], 0.0) / ev[0]))
            out[f"flatness_{side}"] = float(np.sqrt(max(ev[2], 0.0) / ev[0]))

    for key in ("elongation", "sphericity", "blob_volume"):
        left, right = out.get(f"{key}_left"), out.get(f"{key}_right")
        if left is not None and right is not None:
            # Asymmetry matters on its own: early Parkinsonism is typically
            # one-sided, so a large left/right difference is itself a sign.
            out[f"{key}_asymmetry"] = abs(left - right) / max((abs(left) + abs(right)) / 2, 1e-6)
    return out


def extract(volume: np.ndarray, rois: dict[str, np.ndarray] | None = None) -> dict[str, float]:
    """Full feature dict for one resampled volume."""
    rois = rois if rois is not None else load_rois()
    sbr = specific_binding_ratios(volume, rois)
    return {
        **sbr,
        **derived(sbr),
        **shape_features(volume, rois),
        **morphology_features(volume, rois),
        **hottest_sbr(volume, rois),
    }
