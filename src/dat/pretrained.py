"""MedicalNet-pretrained 3D ResNet, fine-tuned on the challenge data.

The one lever this problem has not pulled. 1362 volumes is very few to learn 3D
visual features from scratch -- the from-scratch net demonstrably memorizes,
driving training loss to 0.05 while out-of-fold log loss degrades -- and
transfer learning is the standard answer to exactly that. MedicalNet's ResNets
were pretrained on 3DSeg-8, an aggregation of eight public medical 3D datasets,
so the low-level filters have already seen medical volumes rather than
photographs.

Licensing, since prize eligibility depends on it: the weights are published by
TencentMedicalNet under MIT, and MONAI fetches them from HuggingFace. The
rules permit pre-trained models provided the resulting model can be released
for broad commercial use. Worth re-confirming with the organizers before a
prize is at stake, given they have already ruled that a model inherits
restrictions from the data it was trained on (the PPMI decision).

resnet10 by default rather than the larger variants. It is 14.4M parameters
against 33M for resnet18 and 63M for resnet34, and capacity is the enemy here:
the from-scratch net at 0.9M already overfits this dataset. The pretrained
features are the point, not the depth.

Fine-tuning strategy is deliberately gentle:

  - a low base learning rate, since the backbone starts useful and the risk is
    destroying it rather than failing to fit;
  - a higher rate on the new head, which starts random;
  - the same blur/noise augmentation that made the difference for the
    from-scratch CNN, because a pretrained backbone is if anything more prone
    to leaning on texture cues that do not transfer across scanners.

Two things about the inputs are worth stating. MedicalNet expects
single-channel volumes, which is what we have. And it was trained on CT and MR,
not SPECT -- a real domain gap, and the reason this may transfer poorly however
sound the reasoning. That is what the measurement is for.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# MONAI validates these against how each MedicalNet variant was originally
# built and refuses to load pretrained weights otherwise, so they are not free
# parameters.
_MEDICALNET_CONFIG = {
    "resnet10": {"shortcut_type": "B", "bias_downsample": False},
    "resnet18": {"shortcut_type": "A", "bias_downsample": True},
    "resnet34": {"shortcut_type": "A", "bias_downsample": True},
}

FEATURE_DIM = 512


class MedNet(nn.Module):
    """MedicalNet backbone with a fresh classification head.

    feed_forward=False strips MONAI's own classifier and returns pooled
    features, so the head here is the only randomly initialized part and can be
    given its own learning rate.
    """

    def __init__(self, arch: str = "resnet10", pretrained: bool = True, dropout: float = 0.4):
        super().__init__()
        from monai.networks import nets

        if arch not in _MEDICALNET_CONFIG:
            raise ValueError(f"Unknown arch {arch!r}; expected one of {list(_MEDICALNET_CONFIG)}")

        self.backbone = getattr(nets, arch)(
            pretrained=pretrained,
            spatial_dims=3,
            n_input_channels=1,
            num_classes=1,
            feed_forward=False,
            **_MEDICALNET_CONFIG[arch],
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(FEATURE_DIM, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.dropout(self.backbone(x))).squeeze(-1)

    def param_groups(self, lr: float, head_multiplier: float = 10.0):
        """Backbone at `lr`, head at `lr * head_multiplier`.

        The backbone carries pretrained features worth preserving; the head is
        random and needs to move fast. Training both at the head's rate is the
        usual way to destroy a pretrained backbone in the first few hundred
        steps.
        """
        return [
            {"params": self.backbone.parameters(), "lr": lr},
            {"params": list(self.head.parameters()), "lr": lr * head_multiplier},
        ]


def save_weights(model: nn.Module, path) -> None:
    """State dict only, on CPU, half precision.

    fp16 halves the shipped size -- 14.4M parameters is 58MB at fp32 against
    29MB at fp16 -- and costs nothing measurable at inference, where the
    activations are fp32 anyway. The submission zip is currently 7MB, so this
    is the one component where size is worth thinking about.
    """
    torch.save({k: v.cpu().half() for k, v in model.state_dict().items()}, path)


def load_weights(path, device: str = "cpu", arch: str = "resnet10", **kwargs) -> MedNet:
    """Rebuild the architecture and load fine-tuned weights into it.

    pretrained=False: the fine-tuned state dict replaces every value anyway, and
    fetching MedicalNet's originals would need network access the container
    does not have.
    """
    model = MedNet(arch=arch, pretrained=False, **kwargs)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict({k: v.float() for k, v in state.items()})
    model.to(device)
    model.eval()
    return model
