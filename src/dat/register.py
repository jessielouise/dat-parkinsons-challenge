"""Second-pass alignment of a resampled volume onto a fixed template.

Why a second pass exists. resample.py anchors each scan on the intensity-
weighted centroid of its brightest voxels. That is a reasonable bootstrap, but
it is contaminated by the very thing being predicted: tracer uptake is what
defines the anchor, and disease is a loss of tracer uptake. Measured over the
1362 training scans, the bright-voxel centroid of a pathologic scan sits 1.75
voxels (3.5mm) inferior to a normal one, Cohen's d = 0.36, p = 4e-12.

That is a registration artifact masquerading as signal. The ROI grid ends up
sampling systematically different anatomy in the two classes, which inflates
in-domain scores while making the features less transferable to a center whose
scanners place the head differently.

The fix is to align against a fixed reference instead of a per-scan statistic.
Cross-correlating the whole volume against a template uses the entire striatal
shape rather than the top 1% of voxels, so a dimmer putamen shifts the peak far
less than it shifts a centroid. Crucially the reference is the *same* for every
scan, so whatever bias remains is common-mode rather than label-dependent.

Translation only, deliberately. The volumes are already RAS and already on a
common isotropic grid, so rotation and scale are largely handled upstream by
resample.py; translation is the dominant remaining error. Restricting to three
parameters also means the alignment can be solved globally by FFT rather than
by an iterative optimizer, which removes local minima and any dependence on
initialization -- an optimizer that lands in a different basin for dim scans
would reintroduce exactly the bias this module exists to remove.

Per-scan independence: the template ships inside the submission as a fixed
asset, so registering a test scan uses only that scan and a constant. Nothing
is pooled across the test set.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import ndimage

# Ceiling on the correction, in voxels of the 2mm common grid.
#
# Was 12, which truncated 26 of the 1362 training scans: their correlation peak
# sat on the window edge, so they were displaced by "as far as the search could
# look" rather than by an estimate. Those scans share a cause -- a truncated
# acquisition, fov_z 154mm against 375mm for the rest, so the brain runs off the
# edge of the field and the first-pass intensity anchor lands far from the
# striatum. They scored 0.419 log loss against 0.319 for everything else.
#
# 24 fixes it outright: all 26 then find an interior peak, and the mean
# correction converges (7.5 voxels at both 24 and 32). The wider window is free
# for everyone else -- all 1336 previously-unclipped scans return a
# bit-identical shift, so nothing that was working changes.
MAX_SHIFT = 24


def _zero_mean(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x - x.mean()


def _subvoxel_peak(cc: np.ndarray, peak: tuple[int, ...]) -> np.ndarray:
    """Refine an integer correlation peak by fitting a parabola per axis.

    The correlation surface near its maximum is smooth and locally quadratic,
    so three samples per axis localize the true peak well below the voxel grid.
    Worth doing: a systematic half-voxel (1mm) error would be a meaningful
    fraction of the putamen.
    """
    offset = np.zeros(3, dtype=np.float64)
    for axis in range(3):
        i = peak[axis]
        if i <= 0 or i >= cc.shape[axis] - 1:
            continue
        idx_lo, idx_hi = list(peak), list(peak)
        idx_lo[axis], idx_hi[axis] = i - 1, i + 1
        lo, mid, hi = cc[tuple(idx_lo)], cc[tuple(peak)], cc[tuple(idx_hi)]
        denom = lo - 2.0 * mid + hi
        if abs(denom) > 1e-12:
            # Vertex of the parabola through the three samples, clamped: a
            # quadratic fit to a noisy surface can propose an implausible
            # offset, and anything beyond half a voxel means the integer peak
            # was wrong rather than that the correction is large.
            offset[axis] = float(np.clip(0.5 * (lo - hi) / denom, -0.5, 0.5))
    return offset


def estimate_shift(
    volume: np.ndarray, template: np.ndarray, max_shift: int = MAX_SHIFT
) -> np.ndarray:
    """Translation that best aligns `volume` onto `template`, in voxels.

    Solved globally: the FFT gives the cross-correlation at every possible
    integer displacement at once, so the returned peak is the true optimum over
    the search window rather than whatever a gradient descent happened to find.

    Both inputs are zero-meaned first. Without it the correlation is dominated
    by the product of the two means -- a constant that peaks at zero shift and
    swamps the structure actually being matched.
    """
    if volume.shape != template.shape:
        raise ValueError(f"Shape mismatch: volume {volume.shape} vs template {template.shape}")

    f = np.fft.rfftn(_zero_mean(volume))
    g = np.fft.rfftn(_zero_mean(template))
    cc = np.fft.irfftn(f * np.conj(g), s=volume.shape)
    # Zero displacement sits at index 0 in FFT output; move it to the middle so
    # positive and negative shifts are symmetric around the search window.
    cc = np.fft.fftshift(cc)

    centre = np.array(volume.shape) // 2
    lo = centre - max_shift
    hi = centre + max_shift + 1
    window = cc[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]

    peak = np.unravel_index(int(np.argmax(window)), window.shape)
    shift = np.array(peak, dtype=np.float64) + _subvoxel_peak(window, peak) - max_shift
    # Correlation peaks where volume matches template displaced by +shift, so
    # bringing the volume onto the template means moving it by -shift.
    return -shift


def is_clipped(shift: np.ndarray, max_shift: int = MAX_SHIFT, tol: float = 0.51) -> bool:
    """True if the correlation peak sat on the edge of the search window.

    A peak at the boundary means the true optimum is outside the window, so the
    returned shift is not an estimate of anything -- it is just the furthest the
    search was allowed to look. Applying it moves the volume by a large,
    essentially arbitrary amount, which is worse than not registering at all.
    About 25 of the 1362 training scans hit this, typically ones whose field of
    view clips the brain so the correlation surface has no interior maximum.
    """
    return bool(np.any(np.abs(shift) >= max_shift - tol))


def register_to_template(
    volume: np.ndarray,
    template: np.ndarray,
    max_shift: int = MAX_SHIFT,
    order: int = 1,
    fallback_on_clip: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Align a volume onto the template. Returns (aligned, applied_shift).

    Linear interpolation for the same reason as in resample.py: SPECT is smooth
    and low resolution, and higher-order splines ring around the striatal peak.

    With fallback_on_clip, a boundary peak is discarded and the volume is left
    on its first-pass intensity anchor rather than being displaced by a bogus
    correction. Defaults to off because switching it on changes the cached
    features for those scans, which invalidates the current cross-validated
    numbers until the cache and features are rebuilt.
    """
    shift = estimate_shift(volume, template, max_shift=max_shift)
    if fallback_on_clip and is_clipped(shift, max_shift):
        return np.asarray(volume, dtype=np.float32), np.zeros(3)
    aligned = ndimage.shift(volume, shift, order=order, mode="constant", cval=0.0)
    return aligned.astype(np.float32), shift


@lru_cache(maxsize=4)
def load_template(path=None) -> np.ndarray:
    """Read the template from the shipped ROI asset.

    Cached: inference calls this once per scan, and decompressing the npz for
    every one of them would cost more than the registration it feeds.

    It lives in rois.npz rather than a file of its own because the masks and
    the template must describe the same space; splitting them invites a
    mismatch where ROIs are applied to volumes aligned to a different template.
    """
    from .features import find_roi_asset

    roi_path = path if path is not None else find_roi_asset()
    with np.load(roi_path) as data:
        if "template" not in data.files:
            raise KeyError(
                f"No 'template' in {roi_path}. Rebuild it with scripts/build_rois.py."
            )
        return np.asarray(data["template"], dtype=np.float32)
