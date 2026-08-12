"""A 2D slab view of the striatum, and a small 2D ResNet over it.

Why add a third view at all. The two 3D streams correlate 0.93-0.98 with each
other and only 0.866 with the classical features, and every gain this project
has produced came from giving a model genuinely different information -- shape
descriptors the region means could not see, a finer grid the coarse one could
not resolve. Another 3D CNN would correlate with the ones already here and add
nothing; blending three near-identical models measured as a tie twice.

The architecture follows the Hamburg group's validated pipeline -- a small
ResNet of three stages at 16/32/64 filters over a 72x72 crop -- but the slab
itself does not, and the difference mattered. Their recipe averages six 2mm
transversal slices; taken literally that scored 0.8118 auc here. Rebuilt as a
30-slice maximum projection, the same network reaches 0.9569. See the constants
below for why.

Three properties make it a good third stream rather than a fourth copy:

  - Projecting many slices into one image is not a subsample. It suppresses
    per-slice noise before the network sees anything, which is a different
    noise model than a 3D convolution applies.
  - A 2D network cannot represent z-extent at all, so it must read the in-plane
    comma-to-period shape. It is forced to use different evidence.
  - It is small. 151k parameters against 879k, which matters at 1362 volumes.

It earns its place: 0.2721 -> 0.2515 grouped CV as a third stream, bootstrap CI
[-0.0314,-0.0080], and it is the strongest single model in the ensemble.

The slab is centred on the striatum using the shipped ROI masks rather than on
the volume, so it stays put if the registration frame ever changes.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# The published recipe averages six 2mm slices. That is wrong for this data:
# the striatal masks span 30 slices in z, so six covers a fifth of the
# structure. Their volumes are in MNI with a different striatal extent; ours
# are not, so the slab is sized to what is actually here.
#
# 30 rather than 20 after a sweep. Standalone it is better -- 0.9569 auc and
# 0.2749 log loss against 0.9532 and 0.2834 -- and it leads at every simulated
# resolution up to sigma=1.5, which covers the sigma~1.1 the leaderboard
# implies. It does degrade faster beyond that (+0.1015 against +0.0665 out to
# sigma=3), so this is a deliberate choice to optimize the regime the evidence
# supports rather than one that has not been observed.
#
# MUST match the weights in assets/slab.pt. Retrain if this changes.
SLAB_SLICES = 30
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


# Which anatomical plane each projection axis produces, on the RAS grid where
# axis 0 is left-right, 1 is anterior-posterior, 2 is inferior-superior.
PLANES = {2: "transversal", 1: "coronal", 0: "sagittal"}


def make_slab(
    volume: np.ndarray,
    rois: dict[str, np.ndarray],
    axis: int = 2,
    slices: int = SLAB_SLICES,
    size: int = SLAB_SIZE,
    projection: str = SLAB_PROJECTION,
    centre: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Project `slices` slices through the striatum along `axis`, then crop.

    The axis is a parameter because the three orthogonal projections are three
    genuinely different views of the same volume, and different views are the
    only thing that has reliably improved this ensemble:

      - transversal (axis 2) shows both striata side by side, so left-right
        asymmetry is directly visible;
      - coronal (axis 1) shows their vertical extent, which the transversal
        view projects away entirely;
      - sagittal (axis 0) collapses the two striata onto each other, losing
        lateralization but showing the anterior-posterior profile -- the axis
        along which the putamen degenerates before the caudate.

    Intensity is left as the caller supplied it. The volumes are already
    normalized per scan upstream, and rescaling here would break the
    correspondence with how the other streams see the same data.
    """
    # The ROI masks live in the 2mm/96^3 frame. The fine 1.5mm cache is built
    # already centred on the striatum, so its centre is the volume centre and
    # the masks do not apply -- hence the override.
    centre = centre if centre is not None else striatal_centre(rois)
    c = centre[axis]

    lo = max(0, c - slices // 2)
    hi = min(volume.shape[axis], lo + slices)
    lo = max(0, hi - slices)
    block = np.take(volume, np.arange(lo, hi), axis=axis)
    slab = block.max(axis=axis) if projection == "max" else block.mean(axis=axis)

    # The two axes that survive the projection, in their original order.
    remaining = [a for a in range(3) if a != axis]
    half = size // 2
    starts = [
        int(np.clip(centre[a] - half, 0, max(0, slab.shape[i] - size)))
        for i, a in enumerate(remaining)
    ]
    out = slab[starts[0] : starts[0] + size, starts[1] : starts[1] + size]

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

    def __init__(self, widths: tuple[int, ...] = (16, 32, 64), blocks=(1, 1, 2), dropout: float = 0.3,
                 in_channels: int = 1):
        super().__init__()
        layers = [nn.Conv2d(in_channels, widths[0], 3, padding=1, bias=False),
                  nn.GroupNorm(8, widths[0]), nn.SiLU()]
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
        # Fold channels into the group dimension as well as the batch, so a
        # multi-channel slab (transversal plus coronal) blurs correctly. Each
        # sample's kernel is repeated across its channels, so both planes of a
        # scan are degraded by the same simulated resolution rather than by two
        # independent draws -- they come from one acquisition.
        c = batch.shape[1]
        k = kern.repeat_interleave(c, dim=0)
        x = batch.reshape(1, n * c, *batch.shape[2:])
        x = F.conv2d(x, k.view(n * c, 1, 2 * radius + 1, 1), groups=n * c, padding=(radius, 0))
        x = F.conv2d(x, k.view(n * c, 1, 1, 2 * radius + 1), groups=n * c, padding=(0, radius))
        batch = x.reshape(n, c, *batch.shape[2:])
        amp = rand(n, 1, 1, 1) * 0.10  # broadcasts across channels
        batch = batch + amp * torch.randn(batch.shape, device=device, generator=generator)

    batch = batch * (1.0 + 0.2 * (rand(n, 1, 1, 1) - 0.5))
    return batch


# Test-time views, as (rotation in degrees, x shift, y shift) in the normalized
# coordinates `affine_grid` uses -- 0.04 is about 3 voxels of a 72-voxel slab.
#
# Resolution TTA failed for a reason specific to blur: blurring only ever
# removes information, so every extra view is strictly worse than the observed
# scan and averaging them drags the estimate down. Rotations and shifts do not
# have that asymmetry. The scan sits somewhere inside the registration's
# residual error, and a small rotation either way is as likely to be closer to
# the true pose as further from it, so the perturbations bracket the observation
# instead of degrading it.
#
# The magnitudes are deliberately smaller than the training augmentation (8
# degrees, 0.06 shift): training wants to cover the range, inference wants to
# stay inside it.
GEOM_VIEWS = (
    (0.0, 0.0, 0.0),
    (-6.0, 0.0, 0.0),
    (6.0, 0.0, 0.0),
    (0.0, -0.04, 0.0),
    (0.0, 0.04, 0.0),
    (0.0, 0.0, -0.04),
    (0.0, 0.0, 0.04),
)


def apply_view(batch: torch.Tensor, view: tuple[float, float, float]) -> torch.Tensor:
    """Rotate and shift a batch by a fixed amount.

    Same affine path as the training augmentation, so a view the model sees at
    test time is sampled exactly the way its training examples were, down to the
    interpolation and the zero padding.
    """
    ang, dx, dy = view
    if ang == 0.0 and dx == 0.0 and dy == 0.0:
        return batch
    n = batch.shape[0]
    a = torch.full((n,), ang * np.pi / 180.0, device=batch.device)
    cos, sin = torch.cos(a), torch.sin(a)
    tx = torch.full((n,), dx, device=batch.device)
    ty = torch.full((n,), dy, device=batch.device)
    theta = torch.stack(
        [
            torch.stack([cos, -sin, tx], dim=-1),
            torch.stack([sin, cos, ty], dim=-1),
        ],
        dim=-2,
    )
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    return F.grid_sample(batch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def tta_logits(model: nn.Module, batch: torch.Tensor, mode: str = "mirror") -> torch.Tensor:
    """Average the model's logits over a set of test-time views.

    Averaging happens in logit space, matching every other stream: the blend is
    over probabilities, but within a stream the views are the same model looking
    at one scan, and averaging log-odds is the form that treats them as repeated
    evidence rather than as separate opinions.

      - "none"   : the scan as observed.
      - "mirror" : plus its left-right mirror, which is what ships.
      - "geom"   : each of GEOM_VIEWS, mirrored -- 14 passes.
    """
    if mode == "none":
        return model(batch)
    views = ((0.0, 0.0, 0.0),) if mode == "mirror" else GEOM_VIEWS
    out = None
    for v in views:
        xb = apply_view(batch, v)
        # dims=[2] is the left-right axis: both projection planes put x on the
        # first image axis, which is what makes one flip correct for either.
        z = model(xb) + model(torch.flip(xb, dims=[2]))
        out = z if out is None else out + z
    return out / (2 * len(views))


if __name__ == "__main__":
    net = SlabNet()
    print(f"SlabNet parameters: {sum(p.numel() for p in net.parameters()):,}")
    with torch.no_grad():
        out = net(torch.zeros(2, 1, SLAB_SIZE, SLAB_SIZE))
    print(f"forward ok: (2,1,{SLAB_SIZE},{SLAB_SIZE}) -> {tuple(out.shape)}")
