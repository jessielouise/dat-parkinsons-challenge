"""Left-right mirroring, as augmentation and as test-time averaging.

The brain is bilaterally symmetric and the common grid is axis-aligned RAS
with +x to the right, so reflecting a volume across the sagittal midline
produces a physically valid scan carrying the same diagnosis. That makes
mirroring a label-preserving transform, which is what licenses using it both
to double the training set and to average two views at inference.

Why this is not a no-op. If the pipeline were perfectly symmetric, mirroring an
input and swapping the left/right features back would return exactly the
original feature vector and averaging would change nothing. It is not
symmetric, in two ways that matter:

  - The ROI masks are derived from a real template, not an idealized one. The
    two striatal components come out at 6620 and 6444 voxels, a 2.7% size
    difference, and the anterior/posterior split is chosen per side.
  - The registration template is itself asymmetric for the same reason, so a
    mirrored volume lands at a slightly different correlation peak.

So the two views measure the same anatomy through slightly different rulers.
Averaging them cancels part of that measurement noise. Under log loss that is
worth more than it would be under AUC, because the loss is convex and averaging
therefore cannot hurt in expectation.

Whether the resulting features must also be *symmetrized* is a separate
question this module does not answer: disease frequently starts unilaterally,
but whether it starts on the left or the right is close to arbitrary, so raw
side-specific features may be mostly noise. features.py already provides the
symmetric summaries (min, max, asymmetry) alongside the raw sides.
"""

from __future__ import annotations

import numpy as np

# +x is right on the common grid, so axis 0 is the one to reflect.
_MIRROR_AXIS = 0

_LEFT = "_left"
_RIGHT = "_right"


def mirror_volume(volume: np.ndarray) -> np.ndarray:
    """Reflect across the sagittal midline.

    Reflects about the grid centre rather than an estimated midline. The grid
    centre is where registration has already put the striatum, so the two
    coincide to within the residual registration error; estimating a midline
    per scan would add a second, noisier alignment step on top of the first.
    """
    return np.ascontiguousarray(np.flip(volume, axis=_MIRROR_AXIS))


def swap_sides(feats: dict[str, float]) -> dict[str, float]:
    """Exchange every `*_left` / `*_right` feature pair.

    Applied after extracting features from a mirrored volume, this maps them
    back into the original anatomical frame so they can be averaged with the
    unmirrored view. Without it the two views would disagree by construction
    and averaging would destroy the side-specific signal rather than denoise it.

    Features with no side in their name (asymmetries, min/max across sides,
    whole-striatum means) are already invariant and pass through untouched --
    which doubles as a check on the naming convention: a side-specific feature
    that failed to encode its side in its name would be silently mishandled
    here.
    """
    out: dict[str, float] = {}
    for name, value in feats.items():
        if name.endswith(_LEFT):
            out[name[: -len(_LEFT)] + _RIGHT] = value
        elif name.endswith(_RIGHT):
            out[name[: -len(_RIGHT)] + _LEFT] = value
        else:
            out[name] = value
    return out


def mirrored_features(volume: np.ndarray, rois, template) -> dict[str, float]:
    """Features of the mirrored view, expressed in the original frame.

    Re-registers after mirroring. The reflection is about the grid centre while
    the template's own centre of mass is not exactly there, so a mirrored
    volume sits a fraction of a voxel off; re-aligning it means both views are
    measured in the same space the ROIs were defined in.
    """
    from .features import extract
    from .register import register_to_template

    flipped = mirror_volume(volume)
    aligned, _ = register_to_template(flipped, template)
    return swap_sides(extract(aligned, rois))


def average_features(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    """Mean of two feature dicts over their shared keys."""
    return {k: 0.5 * (a[k] + b[k]) for k in a if k in b}
