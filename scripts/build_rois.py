"""Derive striatal and reference ROI masks from the cached training data.

The masks are built from the mean of ALL cached scans, with labels never
consulted. That matters: striatal location is anatomy, not diagnosis, so the
template needs no labels, and keeping labels out means the ROI definitions
cannot leak outcome information into cross-validation.

The resulting masks are saved as an asset that ships inside the submission zip,
so inference uses byte-identical regions to training.

Anatomy on the common grid (RAS, 2mm isotropic, 96^3, anchored on the striatal
centroid): +x is right, +y is anterior, +z is superior. The mean template shows
the two striata straddling the midline at x=48, centered near y=56, z=48.

Usage:
    python scripts/build_rois.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))
ASSETS = Path(__file__).resolve().parent.parent / "submission" / "assets"

# The cache is selectable so that masks can be rebuilt in a different aligned
# space (see scripts/build_registered_cache.py) and compared against the
# current ones without overwriting the asset that is currently shipping.
# Masks and the volumes they are applied to must come from the SAME space --
# mixing them is silent and produces plausible-looking nonsense.

# Candidate thresholds, as a fraction of the template peak. The script picks
# the lowest one that cleanly separates the two striata: lower captures more of
# each blob (so region means average over more voxels and are more stable),
# but too low and the two sides merge across the midline into one component.
# On the current template the transition sits at 0.55, where the two components
# come out at 5068 and 4952 voxels. That near-symmetry is itself a good check,
# since the two striata should be about equal in size.
CANDIDATE_FRACS = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)

# Components smaller than this are threshold speckle, not anatomy.
MIN_COMPONENT_VOX = 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache_train.npy", help="Cache file under DAT_DATA_DIR.")
    ap.add_argument("--out", default=str(ASSETS / "rois.npz"))
    args = ap.parse_args()

    OUT = Path(args.out)
    cache = DATA_DIR / args.cache
    X = np.load(cache, mmap_mode="r")
    print(f"Building template from {X.shape[0]} scans (labels not used)")

    # Mean in chunks so we never hold the full 4.8GB array in memory.
    template = np.zeros(X.shape[1:], dtype=np.float64)
    for i in range(0, X.shape[0], 100):
        template += np.asarray(X[i : i + 100], dtype=np.float64).sum(axis=0)
    template /= X.shape[0]

    peak = template.max()

    striatum = None
    for frac in CANDIDATE_FRACS:
        candidate = template >= frac * peak
        labelled, n = ndimage.label(candidate)
        if n == 0:
            continue
        sizes = ndimage.sum(candidate, labelled, range(1, n + 1))
        significant = np.nonzero(sizes >= MIN_COMPONENT_VOX)[0]
        if len(significant) == 2:
            a, b = sorted(sizes[significant], reverse=True)
            print(f"  threshold {frac:.2f}: two components, {int(a)} and {int(b)} vox "
                  f"(asymmetry {abs(a - b) / a:.1%})")
            striatum = np.isin(labelled, significant + 1)
            break
        print(f"  threshold {frac:.2f}: {len(significant)} significant components, skipping")

    if striatum is None:
        raise SystemExit(
            "No threshold cleanly separated two striata. The template may be "
            "misaligned; inspect it before trusting anything downstream."
        )

    midline = template.shape[0] // 2
    right = striatum.copy()
    right[:midline] = False
    left = striatum.copy()
    left[midline:] = False

    # Caudate sits anterior to putamen. At SPECT resolution the two are not
    # cleanly separable, so split each side at its own centroid along y. This
    # is an operational split producing an anterior and a posterior striatal
    # compartment, which is what the putamen-to-caudate ratio needs, rather
    # than a claim of exact anatomical segmentation.
    masks: dict[str, np.ndarray] = {}
    for side, mask in (("left", left), ("right", right)):
        ys = np.nonzero(mask)[1]
        split = int(round(ys.mean()))
        anterior = mask.copy()
        anterior[:, :split] = False
        posterior = mask.copy()
        posterior[:, split:] = False
        masks[f"caudate_{side}"] = anterior
        masks[f"putamen_{side}"] = posterior
        print(f"  {side}: split at y={split}, caudate {anterior.sum()} vox, putamen {posterior.sum()} vox")

    # Non-specific reference. Occipital cortex is the clinical standard: it is
    # posterior, has negligible dopamine transporter density, and so carries
    # only non-specific binding. Take a posterior slab, excluding anything near
    # the striatum, and restrict to voxels with real signal so the region sits
    # inside the head rather than in surrounding air.
    ref = np.zeros_like(striatum)
    ys = np.nonzero(striatum)[1]
    posterior_limit = int(ys.min()) - 8
    ref[:, max(0, posterior_limit - 16) : max(1, posterior_limit), :] = True
    in_head = template >= 0.15 * peak
    ref &= in_head
    ref &= ~ndimage.binary_dilation(striatum, iterations=4)
    masks["reference"] = ref
    print(f"  reference: {ref.sum()} vox, posterior of y={posterior_limit}")

    if ref.sum() < 200:
        raise SystemExit(f"Reference region too small ({ref.sum()} vox) to be stable.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, template=template.astype(np.float32), **masks)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
