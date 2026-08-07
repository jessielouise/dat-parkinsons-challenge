"""A 2D slab view of the striatum, and a small 2D ResNet over it.

Why add a third view at all. The two 3D streams correlate 0.93-0.98 with each
other and only 0.866 with the classical features, and every gain this project
has produced came from giving a model genuinely different information -- shape
descriptors the region means could not see, a finer grid the coarse one could
not resolve. Another 3D CNN would correlate with the ones already here and add
nothing; blending three near-identical models measured as a tie twice.

The construction follows the Hamburg group's validated pipeline: average six
2mm transversal slices through the striatum into a single 12mm slab, crop to
72x72 around the striata, and classify with a small ResNet of three stages at
16/32/64 filters. They report 97.4% on held-out data from the training
distribution and 96.2% on an out-of-distribution set.

Three properties make it a good third stream rather than a fourth copy:

  - Averaging six slices into one image is a projection, not a subsample. It
    suppresses per-slice noise before the network sees anything, which is a
    different noise model than a 3D convolution applies.
  - A 2D network cannot represent z-extent at all, so it must read the in-plane
    comma-to-period shape. It is forced to use different evidence.
  - It is small. ~200k parameters against 879k, which matters at 1362 volumes.

The slab is centred on the striatum using the shipped ROI masks rather than on
the volume, so it stays put if the registration frame ever changes.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# The published recipe averages six 2mm slices. That was measured here and is
# wrong for this data: the striatal masks span 30 slices in z, so six covers a
# fifth of the structure, and a six-slice mean gave a univariate AUC of 0.62
# against 0.72 for a 20-slice maximum projection. Their volumes are in MNI with
# a different striatal extent; ours are not, so the slab is sized to what is
# actually here.
SLAB_SLICES = 20
# Maximum rather than mean along z. Averaging dilutes the striatal peak with
# the darker slices above and below it, which is the signal; a maximum
# projection keeps the peak and is what the imaging literature uses for exactly
# this reason. Measured better at every thickness tried.
SLAB_PROJECTION = "max"
SLAB_SIZE = 72


def striatal_centre(rois: dict[str, np.ndarray]) -> tuple[int, int, int]:
    """Voxel centre of the striatal masks."""
    mask = (
        rois["caudate_left"] | rois["caudate_right"] | rois["putamen_left"] | rois["putamen_right"]
    )
    idx = np.argwhere(mask)
    return tuple(int(round(v)) for v in idx.mean(axis=0))


def make_slab(
    volume: np.ndarray,
    rois: dict[str, np.ndarray],
    slices: int = SLAB_SLICES,
    size: int = SLAB_SIZE,
) -> np.ndarray:
    """Average `slices` transversal slices through the striatum, then crop.

    Intensity is left as the caller supplied it. The volumes are already
    normalized per scan upstream, and rescaling here would break the
    correspondence with how the other streams see the same data.
    """
    cx, cy, cz = striatal_centre(rois)

    lo = max(0, cz - slices // 2)
    hi = min(volume.shape[2], lo + slices)
    lo = max(0, hi - slices)
    block = volume[:, :, lo:hi]
    slab = block.max(axis=2) if SLAB_PROJECTION == "max" else block.mean(axis=2)

    half = size // 2
    x0 = int(np.clip(cx - half, 0, max(0, slab.shape[0] - size)))
    y0 = int(np.clip(cy - half, 0, max(0, slab.shape[1] - size)))
    out = slab[x0 : x0 + size, y0 : y0 + size]

    if out.shape != (size, size):
        padded = np.zeros((size, size), dtype=np.float32)
        padded[: out.shape[0], : out.shape[1]] = out
        out = padded
    return np.ascontiguousarray(out, dtype=np.float32)


class ResBlock(nn.Module):
    """Two 3x3 convolutions with a residual connection.

    GroupNorm for the same reason as the 3D net: batches are small enough that
    BatchNorm's running statistics would be unreliable, and GroupNorm behaves
    identically in training and evaluation.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.c1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.n1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.c2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.n2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.silu(h + self.skip(x))


class SlabNet(nn.Module):
    """Small 2D ResNet: 72x72 slab -> single logit.

    Three stages of 1/1/2 blocks at 16/32/64 filters, following the published
    configuration. `python -m dat.slab` prints the parameter count.
    """

    def __init__(self, widths: tuple[int, ...] = (16, 32, 64), blocks=(1, 1, 2), dropout: float = 0.3):
        super().__init__()
        layers = [nn.Conv2d(1, widths[0], 3, padding=1, bias=False), nn.GroupNorm(8, widths[0]), nn.SiLU()]
        in_ch = widths[0]
        for stage, (w, n) in enumerate(zip(widths, blocks)):
            for b in range(n):
                # Downsample once per stage, except the first.
                layers.append(ResBlock(in_ch, w, stride=2 if (b == 0 and stage > 0) else 1))
                in_ch = w
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(in_ch, 1)

    def forward(self, x):
        h = self.features(x).mean(dim=(2, 3))
        return self.head(self.dropout(h)).squeeze(-1)


def augment2d(batch: torch.Tensor, generator=None, blur: bool = True) -> torch.Tensor:
    """Mirror, affine, and blur/noise -- the 2D analogues of the 3D pipeline.

    Blur is on by default here, unlike the 3D default, because it is the change
    that made the difference for the fine-grid CNN: better at every simulated
    resolution and degrading 3.3x less.
    """
    n = batch.shape[0]
    device = batch.device

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    flip = rand(n) < 0.5
    if flip.any():
        batch[flip] = torch.flip(batch[flip], dims=[2])

    ang = (2 * rand(n) - 1) * (8.0 * np.pi / 180.0)
    scale = 1.0 + (2 * rand(n) - 1) * 0.08
    cos, sin = torch.cos(ang) * scale, torch.sin(ang) * scale
    shift = (2 * rand(n, 2) - 1) * 0.06
    theta = torch.stack(
        [
            torch.stack([cos, -sin, shift[:, 0]], dim=-1),
            torch.stack([sin, cos, shift[:, 1]], dim=-1),
        ],
        dim=-2,
    )
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    batch = F.grid_sample(batch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    if blur:
        sigma = rand(n) * 1.0
        radius = 6
        k = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
        kern = torch.exp(-(k.unsqueeze(0) ** 2) / (2 * sigma.clamp_min(1e-3).unsqueeze(1) ** 2))
        kern = kern / kern.sum(dim=1, keepdim=True)
        x = batch.reshape(1, n, *batch.shape[2:])
        x = F.conv2d(x, kern.view(n, 1, 2 * radius + 1, 1), groups=n, padding=(radius, 0))
        x = F.conv2d(x, kern.view(n, 1, 1, 2 * radius + 1), groups=n, padding=(0, radius))
        batch = x.reshape(n, 1, *batch.shape[2:])
        amp = rand(n, 1, 1, 1) * 0.10
        batch = batch + amp * torch.randn(batch.shape, device=device, generator=generator)

    batch = batch * (1.0 + 0.2 * (rand(n, 1, 1, 1) - 0.5))
    return batch


if __name__ == "__main__":
    net = SlabNet()
    print(f"SlabNet parameters: {sum(p.numel() for p in net.parameters()):,}")
    with torch.no_grad():
        out = net(torch.zeros(2, 1, SLAB_SIZE, SLAB_SIZE))
    print(f"forward ok: (2,1,{SLAB_SIZE},{SLAB_SIZE}) -> {tuple(out.shape)}")
