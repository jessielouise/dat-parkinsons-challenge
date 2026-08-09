"""The striatum unwrapped into polar coordinates, per hemisphere.

Why this and not another projection. The two views that failed -- coronal and
sagittal -- failed for opposite reasons, and both are instructive. Sagittal was
the most decorrelated stream ever built here (0.61 against the classical model)
and drew zero blend weight, because collapsing the two striata onto each other
destroys the asymmetry that early Parkinsonism presents with: different, but not
strong. Coronal was strong enough but too similar to what the transversal view
already sees.

So a fourth view has to change the *representation* rather than the viewing
angle, and it should reuse the machinery that is already the strongest stream
here (the 2D slab, 0.9569 auc) rather than inventing new machinery to be weak
with.

Polar unwrapping does that. Each hemisphere's striatum is resampled around its
own centroid into a (radius, angle) image, which makes the diagnostic sign
directly legible along one axis:

  - a healthy striatum is an elongated comma, so its radial extent varies
    strongly with angle -- a bright band that rises and falls across theta;
  - a degenerated one contracts toward a compact period, so that band flattens
    and shortens.

Reading "how far does uptake extend, as a function of direction" is a different
computation from reading a 2D blob, even though the underlying voxels are the
same. Rotation becomes translation along theta, which also makes the model
naturally invariant to residual rotational misalignment -- something the
Cartesian views have to learn.

Both hemispheres are kept as separate channels rather than summed, precisely
because of what sank the sagittal view: left-right asymmetry is diagnostic, and
a representation that discards it starts crippled.
"""

from __future__ import annotations

import numpy as np

from .slab import SLAB_PROJECTION, SLAB_SLICES, striatal_centre

# 20 radial samples out to 20 voxels (40mm) comfortably contains a striatum
# from its own centroid, with margin for residual misregistration. 48 angular
# samples is 7.5 degrees apart, finer than the shape detail present at this
# resolution.
N_RADIUS = 20
MAX_RADIUS = 20.0
N_ANGLE = 48


def _side_centre(rois: dict[str, np.ndarray], side: str) -> tuple[float, float]:
    """In-plane centroid of one hemisphere's striatal mask."""
    mask = rois[f"caudate_{side}"] | rois[f"putamen_{side}"]
    idx = np.argwhere(mask)
    return float(idx[:, 0].mean()), float(idx[:, 1].mean())


def make_polar(
    volume: np.ndarray,
    rois: dict[str, np.ndarray],
    slices: int = SLAB_SLICES,
    n_radius: int = N_RADIUS,
    max_radius: float = MAX_RADIUS,
    n_angle: int = N_ANGLE,
) -> np.ndarray:
    """Return a (2, n_radius, n_angle) image: one channel per hemisphere.

    The projection through z is the same maximum-intensity slab the Cartesian
    stream uses, so the two views differ only in how the resulting plane is
    sampled. That is deliberate -- it isolates the representation change rather
    than confounding it with a different amount of z information.
    """
    _, _, cz = striatal_centre(rois)
    lo = max(0, cz - slices // 2)
    hi = min(volume.shape[2], lo + slices)
    lo = max(0, hi - slices)
    block = volume[:, :, lo:hi]
    plane = block.max(axis=2) if SLAB_PROJECTION == "max" else block.mean(axis=2)

    radii = np.linspace(0.0, max_radius, n_radius)
    angles = np.linspace(0.0, 2.0 * np.pi, n_angle, endpoint=False)
    # Sample points for every (radius, angle) pair at once.
    dx = np.outer(radii, np.cos(angles))
    dy = np.outer(radii, np.sin(angles))

    out = np.zeros((2, n_radius, n_angle), dtype=np.float32)
    for c, side in enumerate(("left", "right")):
        cx, cy = _side_centre(rois, side)
        xs = np.clip(cx + dx, 0, plane.shape[0] - 1.001)
        ys = np.clip(cy + dy, 0, plane.shape[1] - 1.001)

        # Bilinear interpolation, written out because the sample points are an
        # arbitrary grid rather than a regular one.
        x0 = np.floor(xs).astype(np.int32)
        y0 = np.floor(ys).astype(np.int32)
        fx = xs - x0
        fy = ys - y0
        out[c] = (
            plane[x0, y0] * (1 - fx) * (1 - fy)
            + plane[x0 + 1, y0] * fx * (1 - fy)
            + plane[x0, y0 + 1] * (1 - fx) * fy
            + plane[x0 + 1, y0 + 1] * fx * fy
        )
    return out


def mirror_polar(image: np.ndarray) -> np.ndarray:
    """Left-right mirror of a polar image: swap channels and reflect the angle.

    Reflecting x maps an angle theta to pi - theta, which on a discrete grid
    starting at zero is a reversal of the angular axis with a one-sample roll.
    Getting this wrong would make the mirror augmentation silently wrong rather
    than error, so it is checked in `python -m dat.polar`.
    """
    flipped = np.roll(image[:, :, ::-1], 1, axis=2)
    return flipped[::-1].copy()


def augment_polar(batch, generator=None):
    """Augmentation in polar coordinates, where the natural moves differ.

    Every transform here is the polar equivalent of one the Cartesian streams
    use, and applying the Cartesian versions directly would be wrong:

      - rotation is a roll along theta, not a resampling;
      - the left-right mirror swaps the hemisphere channels *and* reverses
        theta, where flipping the image array would reverse radius instead and
        turn the striatum inside out;
      - a size change is a scale along radius only.
    """
    import torch
    import torch.nn.functional as F

    n = batch.shape[0]
    device = batch.device

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    # Mirror: swap hemispheres and reverse the angular axis.
    flip = rand(n) < 0.5
    if flip.any():
        m = batch[flip].flip(dims=[3]).roll(1, dims=3)
        batch[flip] = m.flip(dims=[1])

    # Rotation, as a circular shift along theta. Free of interpolation, which
    # is the point of working in this parameterization.
    shift = int(torch.randint(-3, 4, (1,), device=device, generator=generator).item())
    if shift:
        batch = batch.roll(shift, dims=3)

    # Radial scale: a slightly larger or smaller striatum.
    scale = 1.0 + float((2 * rand(1) - 1).item()) * 0.10
    r = batch.shape[2]
    resized = F.interpolate(batch, size=(max(4, int(round(r * scale))), batch.shape[3]),
                            mode="bilinear", align_corners=False)
    batch = F.interpolate(resized, size=(r, batch.shape[3]), mode="bilinear", align_corners=False)

    batch = batch * (1.0 + 0.2 * (rand(n, 1, 1, 1) - 0.5))
    return batch + 0.02 * torch.randn(batch.shape, device=device, generator=generator)


if __name__ == "__main__":
    # A synthetic comma and a synthetic period, to confirm the transform makes
    # the distinction legible along the radial axis.
    grid = np.zeros((96, 96, 96), dtype=np.float32)
    rois = {
        f"{part}_{side}": np.zeros((96, 96, 96), dtype=bool)
        for part in ("caudate", "putamen")
        for side in ("left", "right")
    }
    for side, cx in (("left", 38), ("right", 58)):
        rois[f"caudate_{side}"][cx - 3 : cx + 3, 48:54, 45:55] = True
        rois[f"putamen_{side}"][cx - 3 : cx + 3, 42:48, 45:55] = True
    # Elongated blob on the left, compact on the right.
    grid[35:41, 38:58, 45:55] = 1.0
    grid[55:61, 46:52, 45:55] = 1.0

    img = make_polar(grid, rois)
    extent = (img > 0.5).sum(axis=1)  # radial reach per angle
    print(f"polar image shape: {img.shape}")
    print(f"elongated side, radial extent varies {extent[0].min()}-{extent[0].max()}")
    print(f"compact side,   radial extent varies {extent[1].min()}-{extent[1].max()}")
    back = mirror_polar(make_polar(grid[::-1].copy(), rois))
    print(f"mirror consistency (should be ~0): {np.abs(back - img).mean():.4f}")
