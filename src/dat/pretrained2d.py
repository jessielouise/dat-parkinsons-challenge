"""An ImageNet-pretrained 2D backbone over the striatal slab.

Why this is not the MedicalNet mistake repeated. MedicalNet was a 3D network
pretrained on CT and MR, asked to read SPECT: a large domain gap, 28MB of
weights, and it scored 0.9027 auc and drew zero blend weight. The slab is
already a 72x72 single-channel *image*, which is exactly what a 2D ImageNet
backbone consumes, and ImageNet transfer to small medical images is the most
standard technique in this problem space rather than an exotic one.

The specific reason to want it here is transfer, not raw fit. Every model in
this ensemble is trained from scratch on 1362 volumes drawn from seven scanners,
so its low-level features are free to encode those seven scanners' texture. The
board says exactly that is what costs us: cross-validated auc 0.9638 against
0.9542 on the test centers, a gap of 0.0096 that has now held constant across
two submissions. Pretrained early layers are fitted to millions of natural
images and to none of our scanners, which is the mechanism by which they might
close it.

Three things this has to get right, all of them about capacity:

  - **Channels.** ImageNet weights are RGB. timm sums the pretrained conv1
    kernels across the colour axis for in_chans=1, which preserves the learned
    filter shapes rather than reinitialising them.
  - **Scale.** ImageNet features are learned at ~224px, and a 72px input puts
    the striatum at a spatial scale the pretrained kernels never saw, with
    resnet18's /32 downsampling leaving a 2x2 map. Upsampling costs nothing but
    compute and lets the pretrained filters operate where they were trained.
  - **Overfitting.** 11.2M parameters against 1362 images is 45x the shipped
    slab. The freeze option exists for that: holding the early stages fixed
    keeps the transferred features transferred instead of letting 1362 SPECT
    scans overwrite them with the same scanner texture we are trying to escape.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Backbone2D(nn.Module):
    """A timm classifier over a single-channel slab, returning a flat logit.

    Returns shape (N,) rather than (N,1) to match SlabNet, so the training loop,
    the mirror averaging and the out-of-fold writer all work unchanged.
    """

    def __init__(
        self,
        name: str = "resnet18",
        pretrained: bool = True,
        img_size: int | None = 224,
        drop_rate: float = 0.3,
        freeze_stages: int = 0,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        import timm

        self.img_size = img_size
        self.model = timm.create_model(
            name,
            pretrained=pretrained,
            num_classes=1,
            in_chans=in_channels,
            drop_rate=drop_rate,
        )
        if freeze_stages:
            self._freeze(freeze_stages)

    def _freeze(self, n: int) -> None:
        """Freeze the first n top-level children, stem included.

        Deliberately structural rather than by name: timm's stage attributes
        differ across families, and freezing by position works for any of them.
        Frozen BatchNorm matters as much as frozen weights here -- a running
        mean that keeps updating on SPECT is no longer the pretrained feature.
        """
        children = [c for c in self.model.children()]
        for child in children[:n]:
            for p in child.parameters():
                p.requires_grad_(False)
            for m in child.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    m.track_running_stats = False

    def train(self, mode: bool = True):
        super().train(mode)
        # Re-assert eval on frozen BatchNorm, which nn.Module.train() would
        # otherwise switch back on every epoch.
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d) and not m.track_running_stats:
                m.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.img_size and x.shape[-1] != self.img_size:
            x = F.interpolate(
                x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
            )
        return self.model(x).squeeze(-1)


if __name__ == "__main__":
    net = Backbone2D(pretrained=False)
    n = sum(p.numel() for p in net.parameters())
    t = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"resnet18 @1ch: {n:,} params ({t:,} trainable)")
    print("out:", tuple(net(torch.randn(2, 1, 72, 72)).shape))
