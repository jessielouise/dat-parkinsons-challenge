"""Register each scan against a bank of templates spanning uptake severity.

Why a single template is not enough. Correlation-based alignment is driven by
the striatal hotspot -- which is the structure the disease destroys. A scan with
badly reduced uptake has a smaller, dimmer blob, so aligning it against a
template built from the average scan pulls it systematically off. That is not
speculation here: measured on the training set, the bright-voxel centroid of a
pathologic scan sits about 1.75 voxels below a normal one, and after
single-template registration the residual was 1.93 voxels. Registration did not
remove the label-dependent bias; it just moved it.

Apostolova et al. addressed this on 1702 clinical scans by normalizing against
eight templates spanning normal through graded Parkinson-typical reduction
rather than one, and reported better discriminative power.

Building severity-graded templates would normally require labels, which would
then have to be rebuilt inside every cross-validation fold or the estimate is
optimistic. That is avoided here: severity is legible in the image itself. Each
scan is scored by its own striatal-to-reference uptake ratio, the scans are
split into quantile bins on that ratio, and a template is averaged within each
bin. No label is read at any point, so the templates are fixed assets that can
ship with the submission and be applied to a test scan in isolation.

Two things come out of matching:

  - a better alignment, because a degenerate scan is aligned against a
    degenerate reference rather than a healthy one;
  - the identity of the best-matching template, which is a severity estimate
    derived from whole-striatum shape rather than from any single ROI mean,
    and is available as a feature.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .register import estimate_shift

# Five bins across the uptake range. Enough to separate a healthy comma from a
# collapsed period with intermediate stages between, few enough that each bin
# still averages ~270 training scans into a smooth template.
N_TEMPLATES = 5


def severity_score(volume: np.ndarray, rois: dict[str, np.ndarray]) -> float:
    """Uptake in the striatum relative to the reference region.

    Deliberately label-free and deliberately crude: this only has to order
    scans well enough to bin them, and any monotone function of uptake gives
    the same bins.
    """
    striatum = (
        rois["caudate_left"] | rois["caudate_right"] | rois["putamen_left"] | rois["putamen_right"]
    )
    reference = float(volume[rois["reference"]].mean())
    if reference <= 0:
        return 0.0
    return float(volume[striatum].mean()) / reference


def build_templates(
    cache, rois: dict[str, np.ndarray], n: int = N_TEMPLATES, batch: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Average the registered volumes within each severity bin.

    Returns (templates, bin_edges). Bins are quantiles of the severity score,
    so each holds a similar number of scans and the templates are equally well
    determined -- rather than equal-width bins, where the extremes would be
    averaged from a handful of scans and stay noisy.
    """
    scores = np.array([severity_score(np.asarray(cache[i]), rois) for i in range(cache.shape[0])])
    edges = np.quantile(scores, np.linspace(0, 1, n + 1))
    # Nudge the ends so the extreme scans fall inside a bin rather than outside.
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    assign = np.clip(np.digitize(scores, edges[1:-1]), 0, n - 1)

    templates = np.zeros((n, *cache.shape[1:]), dtype=np.float32)
    for b in range(n):
        idx = np.flatnonzero(assign == b)
        acc = np.zeros(cache.shape[1:], dtype=np.float64)
        for start in range(0, len(idx), batch):
            chunk = idx[start : start + batch]
            acc += np.asarray(cache[chunk], dtype=np.float64).sum(axis=0)
        templates[b] = (acc / max(len(idx), 1)).astype(np.float32)
    return templates, edges


def _ncc_at(volume: np.ndarray, template: np.ndarray, shift: np.ndarray) -> float:
    """Normalized cross-correlation after applying `shift` to the volume.

    Normalized, because the templates differ in total intensity by
    construction -- a bright healthy template would win a raw-correlation
    contest against every scan regardless of shape, which is precisely the
    comparison being made here.
    """
    moved = ndimage.shift(volume, shift, order=1, mode="constant", cval=0.0)
    a = moved - moved.mean()
    b = template - template.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def match(
    volume: np.ndarray, templates: np.ndarray, max_shift: int | None = None
) -> tuple[int, np.ndarray, np.ndarray]:
    """Align `volume` to each template; return (best index, its shift, all NCCs).

    Every template is tried rather than searching cleverly: there are only five
    and an FFT alignment is milliseconds, so the exhaustive answer is both
    cheaper to reason about and free of any initialization dependence.
    """
    shifts, nccs = [], []
    for t in templates:
        shift = estimate_shift(volume, t) if max_shift is None else estimate_shift(volume, t, max_shift=max_shift)
        shifts.append(shift)
        nccs.append(_ncc_at(volume, t, shift))
    nccs = np.asarray(nccs)
    best = int(np.argmax(nccs))
    return best, shifts[best], nccs


def match_features(nccs: np.ndarray, best: int) -> dict[str, float]:
    """Turn a template match into features.

    The index alone is a severity estimate read from whole-striatum shape
    rather than from a single ROI mean. The margin says how confidently the
    scan sits in that bin, and the profile across templates carries the shape
    of the match, which is finer-grained than the winner alone.
    """
    order = np.argsort(nccs)[::-1]
    out = {
        "tpl_best": float(best),
        "tpl_best_ncc": float(nccs[best]),
        "tpl_margin": float(nccs[order[0]] - nccs[order[1]]) if len(nccs) > 1 else 0.0,
        # Centre of mass over templates: a smooth severity estimate that does
        # not jump when two neighbouring templates are nearly tied.
        "tpl_centroid": float((np.arange(len(nccs)) * nccs).sum() / nccs.sum())
        if nccs.sum() > 0
        else 0.0,
    }
    for i, v in enumerate(nccs):
        out[f"tpl_ncc_{i}"] = float(v)
    return out
