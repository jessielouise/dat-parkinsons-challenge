"""A small 3D CNN over the registered 96^3 volumes.

What this is for. The classical features reduce each scan to four region means
and some ratios of them. That throws away shape, and shape is most of what a
clinician actually reads: a healthy striatum is an elongated comma, a
degenerating one contracts toward a compact period and loses its posterior tail
first. A convolutional net can see that directly. It is the one modeling change
with a plausible path to a large gain rather than an incremental one.

Design is dominated by having 1362 training volumes, which is very few:

  - Small and shallow. Four stages of 16-128 channels, ~0.9M parameters. A
    3D ResNet-18 has ~33M and would memorize 1362 volumes in a couple of
    epochs. Capacity is the enemy here, not the goal. (`python -m dat.cnn`
    prints the exact count -- keep this comment honest if the widths change.)
  - Aggressive downsampling early. The input is 96^3 = 884k voxels of which the
    striatum occupies a few thousand; stride-2 convolutions get to a coarse
    representation cheaply and keep activation memory small enough for an 8GB
    card.
  - Global average pooling instead of a flatten. A flatten over a 6^3 feature
    map would put ~27k weights into the classifier head alone and tie the model
    to exact voxel positions, which is precisely the registration-dependence
    worth avoiding.
  - Dropout before the head, and heavy augmentation at train time.

Augmentation is deliberately restricted to transforms that preserve the
diagnosis: left-right mirroring (the brain is symmetric and the grid is
axis-aligned RAS), small rigid shifts and rotations (residual registration
error is real, so the model should be invariant to it), intensity scaling (the
absolute count level is not comparable across centers anyway), and noise.
Nothing is applied that could turn a normal scan into an abnormal-looking one:
no elastic deformation of the striatum, no region dropout, no aggressive
gamma.

Weights are saved as a plain state_dict of tensors and loaded with
weights_only=True, for the same reason the classical model ships as JSON: a
pickled nn.Module carries the class definition and breaks when the code or the
torch version moves. The architecture lives here, in code that ships in the
submission, and only the numbers travel.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Conv-Norm-Activation, optionally strided.

    GroupNorm rather than BatchNorm: batches here are small (8-16 volumes on an
    8GB card), and BatchNorm's running statistics are unreliable at that size.
    GroupNorm normalizes per sample, so it behaves identically in training and
    evaluation, which also removes a class of train/inference discrepancy.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, groups: int = 8):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm = nn.GroupNorm(min(groups, out_ch), out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm(self.conv(x)))


class DaTNet(nn.Module):
    """Compact 3D CNN, 96^3 -> single logit."""

    def __init__(self, widths: tuple[int, ...] = (16, 32, 64, 128), dropout: float = 0.4):
        super().__init__()
        stages = []
        in_ch = 1
        for width in widths:
            # One strided conv to halve resolution, one at stride 1 to mix.
            stages.append(ConvBlock(in_ch, width, stride=2))
            stages.append(ConvBlock(width, width, stride=1))
            in_ch = width
        self.features = nn.Sequential(*stages)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(in_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        # Global average pool over the spatial dims.
        h = h.mean(dim=(2, 3, 4))
        return self.head(self.dropout(h)).squeeze(-1)


def _warp(
    batch: torch.Tensor,
    generator: torch.Generator | None,
    rotate_deg: float,
    scale_pct: float,
    shear: float,
    shift_norm: float,
    elastic: float,
    control: int = 4,
) -> torch.Tensor:
    """Random affine plus elastic warp, resampled once on the GPU.

    This is the transform family torchio provides as RandomAffine and
    RandomElasticDeformation, implemented with affine_grid/grid_sample instead
    of calling torchio. The reason is throughput, not preference: torchio's
    versions are SimpleITK-backed and run on CPU at order 100ms per volume,
    which at batch 16 costs ~1.6s per step against ~0.12s for the whole step
    today. Training here is already data-loading-bound (the GPU sat at 58%
    through both runs), so CPU-side augmentation would make it several times
    slower to no benefit. torchio remains the right tool when the transforms
    are the expensive part rather than the transfer.

    Affine and elastic are composed into a single sampling grid so the volume
    is interpolated once. Warping twice would blur the striatal edge twice,
    and edge sharpness is close to what the model is reading.
    """
    n = batch.shape[0]
    device = batch.device

    def sym(*shape):
        # Uniform on [-1, 1].
        return 2.0 * torch.rand(*shape, device=device, generator=generator) - 1.0

    ang = sym(n, 3) * (rotate_deg * np.pi / 180.0)
    cos, sin = torch.cos(ang), torch.sin(ang)
    zero = torch.zeros(n, device=device)
    one = torch.ones(n, device=device)

    def stack3(rows):
        return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)

    rx = stack3([[one, zero, zero], [zero, cos[:, 0], -sin[:, 0]], [zero, sin[:, 0], cos[:, 0]]])
    ry = stack3([[cos[:, 1], zero, sin[:, 1]], [zero, one, zero], [-sin[:, 1], zero, cos[:, 1]]])
    rz = stack3([[cos[:, 2], -sin[:, 2], zero], [sin[:, 2], cos[:, 2], zero], [zero, zero, one]])
    mat = rz @ ry @ rx

    mat = mat * (1.0 + sym(n, 1, 1) * scale_pct)
    if shear > 0:
        off = sym(n, 3, 3) * shear
        off = off * (1.0 - torch.eye(3, device=device))  # shear only, scale already applied
        mat = mat + off

    theta = torch.cat([mat, (sym(n, 3) * shift_norm).unsqueeze(-1)], dim=-1)
    grid = torch.nn.functional.affine_grid(theta, batch.shape, align_corners=False)

    if elastic > 0:
        # A coarse random displacement field, smoothly upsampled -- the same
        # construction as a B-spline deformation with `control` knots per axis.
        # Deliberately small (about a voxel): the comma-to-period collapse this
        # model reads is itself a shape change, so a large deformation could
        # turn a healthy striatum into a pathologic-looking one and silently
        # corrupt the label.
        coarse = torch.randn(
            n, 3, control, control, control, device=device, generator=generator
        )
        field = torch.nn.functional.interpolate(
            coarse, size=batch.shape[2:], mode="trilinear", align_corners=False
        )
        grid = grid + elastic * field.permute(0, 2, 3, 4, 1)

    return torch.nn.functional.grid_sample(
        batch, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )


def augment(
    batch: torch.Tensor, generator: torch.Generator | None = None, strong: bool = False
) -> torch.Tensor:
    """Label-preserving augmentation, applied per sample on the GPU.

    Done on-device on whole batches rather than in a DataLoader worker: the
    volumes are already resident as a memmapped array, so the transfer
    dominates and CPU-side augmentation would leave the GPU idle.

    `strong` swaps the integer-voxel shift for a full affine (rotation, scale,
    shear, subvoxel translation) plus a small elastic warp. The motivation is
    measured: at 100 epochs this network drives training loss to 0.05 while its
    out-of-fold log loss degrades badly, so it is memorizing, and with only 1362
    volumes and no usable external data the remaining lever is to make each
    volume look like more of them. Every transform stays inside the range of
    plausible head positioning and scanner variation, so none of them should
    change a diagnosis.
    """
    n = batch.shape[0]
    device = batch.device

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    # Left-right mirror, per sample. Axis 2 of (N, C, X, Y, Z) is x = left-right.
    flip = rand(n) < 0.5
    if flip.any():
        batch[flip] = torch.flip(batch[flip], dims=[2])

    if strong:
        batch = _warp(
            batch,
            generator,
            rotate_deg=8.0,
            scale_pct=0.08,
            shear=0.04,
            shift_norm=0.06,
            elastic=0.025,
        )
    else:
        # Small rigid shift, up to +/-3 voxels, covering residual registration
        # error.
        shifts = torch.randint(-3, 4, (n, 3), device=device, generator=generator)
        for i in range(n):
            sx, sy, sz = (int(v) for v in shifts[i])
            if sx or sy or sz:
                batch[i] = torch.roll(batch[i], shifts=(sx, sy, sz), dims=(1, 2, 3))

    # Global intensity scale. Absolute counts vary with dose and scanner and
    # carry no diagnostic meaning, so the model should ignore this factor.
    scale = 1.0 + 0.2 * (rand(n, 1, 1, 1, 1) - 0.5)
    batch = batch * scale

    # Mild additive noise, proportional to the volume's own scale.
    batch = batch + 0.02 * torch.randn(batch.shape, device=device, generator=generator)
    return batch


@torch.no_grad()
def predict_logits(model: nn.Module, X, device: str, batch_size: int = 16, tta: bool = True):
    """Score volumes, optionally averaging over the left-right mirror.

    Averages in logit space rather than probability space: the two views are
    two noisy estimates of the same quantity, and logits are the scale on which
    that noise is closer to symmetric.
    """
    model.eval()
    out = []
    for start in range(0, len(X), batch_size):
        block = np.asarray(X[start : start + batch_size], dtype=np.float32)
        t = torch.from_numpy(block).unsqueeze(1).to(device)
        logits = model(t)
        if tta:
            logits = 0.5 * (logits + model(torch.flip(t, dims=[2])))
        out.append(logits.float().cpu().numpy())
    return np.concatenate(out)


def save_weights(model: nn.Module, path) -> None:
    """State dict only, on CPU. No pickled module, no optimizer, no device."""
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)


def load_weights(path, device: str = "cpu", **kwargs) -> DaTNet:
    """Rebuild the architecture from code and load the numbers into it."""
    model = DaTNet(**kwargs)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    net = DaTNet()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"DaTNet parameters: {n_params:,}")
    with torch.no_grad():
        out = net(torch.zeros(2, 1, 96, 96, 96))
    print(f"forward pass ok: input (2,1,96,96,96) -> output {tuple(out.shape)}")
