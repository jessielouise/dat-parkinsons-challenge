"""Domain-adversarial training: make the features unable to identify the centre.

The transfer gap is the last thing standing. It has survived resolution shift,
preprocessing failure, rotation, calibration in three forms, and seven candidate
fourth streams, and it reproduces at exactly 0.0096 auc across two structurally
different submissions. The competition dataset spans ten centers and we can
identify seven, so the test set almost certainly contains sites we have never
seen.

Domain-adversarial training is the standard method for exactly that problem. A
second head tries to predict which centre a scan came from, and a gradient
reversal layer between it and the trunk means the trunk is optimised to make
that prediction *fail*. What survives is a representation that separates
pathologic from normal while carrying as little centre-specific information as
it can -- which is the property we want on a scanner nobody has seen.

**Why this is not the same as the augmentation work.** Blur and multi-resolution
training make the model tolerant of a *named* nuisance we knew how to simulate.
This does not require naming it: whatever it is about a centre that the trunk
could latch onto, the adversary finds it and the reversal punishes it. That
matters here because resolution was measured and ruled out, so the remaining
difference is something we cannot write down.

**The honest difficulty.** Leave-one-centre-out matches 5-fold on our data --
no drop -- so ordinary validation cannot see this working. That is not a reason
to ship on faith; it is a reason to build a harsher instrument, which
scripts/domain_shift.py does by training on a few centres and testing on the
rest. A gap that LOCO cannot resolve at six training centres becomes visible at
three.

The gradient reversal weight lambda is the one knob. Too small and the adversary
is ignored; too large and the trunk destroys class information to hide the
centre. The schedule below ramps it from zero, which is standard: an adversary
fighting a randomly initialised trunk produces noise, not invariance.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _GradientReversal(torch.autograd.Function):
    """Identity forwards, negated-and-scaled backwards."""

    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return _GradientReversal.apply(x, lambd)


class DomainAdversarial(nn.Module):
    """Wrap a SlabNet with a centre-prediction head behind gradient reversal.

    The wrapper holds the SlabNet rather than modifying it, so
    `model.slab.state_dict()` is exactly what the unmodified inference path
    loads. The adversary is training scaffolding and never ships -- keeping it
    out of the saved weights means the container needs no knowledge of it.
    """

    def __init__(self, slab: nn.Module, n_domains: int, hidden: int = 64):
        super().__init__()
        self.slab = slab
        width = slab.head.in_features
        # A small MLP rather than a linear probe: a linear adversary is too weak
        # to find centre information that is present but not linearly readable,
        # and an adversary that cannot find it applies no pressure.
        self.domain_head = nn.Sequential(
            nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, n_domains)
        )

    def forward(self, x: torch.Tensor, lambd: float = 0.0):
        h = self.slab.features(x).mean(dim=(2, 3))
        logit = self.slab.head(self.slab.dropout(h)).squeeze(-1)
        domain = self.domain_head(grad_reverse(h, lambd))
        return logit, domain


def lambda_schedule(step: int, total: int, max_lambda: float) -> float:
    """Ramp lambda from 0 following the DANN paper's 2/(1+exp(-10p)) - 1 curve.

    Starting at full strength makes the adversary fight a randomly initialised
    trunk, which produces noise rather than invariance. The ramp lets the trunk
    learn the task first and then be pressured to forget the centre.
    """
    p = min(1.0, max(0.0, step / max(1, total)))
    return max_lambda * (2.0 / (1.0 + torch.exp(torch.tensor(-10.0 * p))).item() - 1.0)
