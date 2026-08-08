# Roadmap

Live working notes. What is left to try, what has been ruled out, and why.

## The reframe that should drive everything

| | AUROC |
| --- | --- |
| our grouped CV | **0.9612** |
| leaderboard #1 team | 0.9559 |
| **our leaderboard** | **0.9261** |

Our cross-validated AUROC already exceeds the leading team's *leaderboard*
AUROC. The model is not the bottleneck; the **0.026 transfer gap** is. If it
were zero we would be first, and no model improvement is worth as much as
closing it.

One measurement sharpens this. Leave-one-center-out on our own data shows no
drop at all (0.9370 LOCO against 0.9357 5-fold), so held-out centers *within*
the training set transfer fine. The test centers must therefore be more unlike
our data than our own centers are unlike each other -- which means no internal
split can simulate them, however carefully constructed.

Roughly 0.04 of the gap remains unexplained after resolution shift is
accounted for.

## Open work

### 1. Acquisition-realistic augmentation (highest value)

Gaussian blur is a crude proxy for "a different scanner". The faithful version
is to resample each volume through a random native-like grid -- 2.3, 3.3, 3.9,
4.4mm -- and back onto the common grid. That reproduces the actual operator:
partial-volume effects, interpolation artifacts, anisotropic sampling, genuine
information loss. Blur reproduces only the smoothing.

Training spacings span 1.47-4.42mm, so the full range can be synthesised from
every scan.

Implementation differs by stream:

- **3D CNN**: on-GPU round trip (`F.interpolate` down then up) during training,
  same pattern as the blur augmentation.
- **Slab**: must be a cache. The resampling has to happen in 3D *before* the
  projection, so it cannot be a 2D augmentation. Precompute slabs at several
  simulated spacings (~28MB each) and sample among them per batch.

**Result: shipped for the slab, tie for the 3D CNN.**

Stress-tested with the resampling operator rather than blur, since testing
resample-augmentation against Gaussian blur would have rigged it in blur's
favour.

The 3D CNN gained robustness but not enough to matter: degradation over
1.5-4.42mm fell from +0.0126 to +0.0075, a 40% cut, but the blur-augmented
model was already robust to resampling and the stream carries only 0.15 weight.
Blend tie (0.2515 -> 0.2518), and the two models correlate 0.9915.

The slab is the win. Trained across six spacings its degradation goes
*negative* -- 0.2783 at native, 0.2696 at 4.42mm -- because it is fitted to the
average of the acquisition range, so coarse volumes are on-distribution and the
pristine one is slightly off. It crosses over by 3.0mm. Blend 0.2515 -> 0.2498,
auc 0.9612 -> 0.9622, a tie at native (CI [-0.0055,+0.0020]) and better
everywhere coarser. Shipped on the same reasoning as blur augmentation and the
hottest-voxel features.

### 2. Calibrate for the expected shift, not for sigma=0

Clip bound and blend weights are all chosen at sigma=0, which is demonstrably
not where the test set sits (the leaderboard implies sigma~1.1). Re-selecting
them to minimise loss at that shift, or averaged across the plausible range,
targets the log-loss half of the gap directly. Free -- `scripts/stress_test.py`
already produces the curves.

### 3. Seed ensembling -- DONE, tie

Three seeds on the slab improved it standalone (0.2749 -> 0.2726) but the blend
did not move: 0.2515 -> 0.2516, CI [-0.0026,+0.0028]. The blend already averages
three streams, so within-stream averaging has little left to remove. Not
shipped; it would triple the slab weights in the zip for nothing.

### 4. Measure accumulated selection bias

Dozens of decisions have now been made against one CV -- features, weights,
epochs, architectures, thresholds. Each leaks a little, and the total could be
a real share of the unexplained 0.04.

The clean test is a center held out from *all* development and touched once at
the end. It costs training data and is awkward this late, but if selection bias
is material then we are optimising a number that has drifted from reality, and
no modelling fixes that.

### 5. Diagnose the residual

- A constant-probability submission measures test prevalence exactly, which
  separates prior shift from genuine difficulty. Diagnostic only -- hard-coding
  a leaderboard-derived intercept would breach the reproducibility clause. Note
  it cannot explain the AUROC drop, only the log-loss one.
- Center 3.3 has five scans carrying 74% of its loss. If the test set contains
  more of that kind, it would show up exactly like this.

## Ruled out

| idea | outcome |
| --- | --- |
| mirror augmentation | tie -- views already correlate 0.995 |
| isotonic calibration | worse than plain clipping |
| clip selection as the CV/LB gap | disproved; every center picks 0.02-0.03 |
| fold structure / LOCO | disproved; LOCO matches 5-fold |
| center fingerprint leakage | real flaw, fixed, changed nothing (0.004) |
| multi-template registration | bias **doubled**; templates built on already-registered data inherit its bias |
| resolution TTA | measurably worse; blur only adds, so extra views are strictly more degraded |
| geometric augmentation (affine/elastic) | tie at 40 epochs |
| extra 3D CNN streams | tie; CNNs correlate 0.93-0.98 with each other |
| coronal projection | tie |
| sagittal projection | zero blend weight |
| MedicalNet pretraining | 0.9027 auc, zero weight; CT/MR to SPECT domain gap |

## Rules that have earned their place

- **Verify with paired bootstrap CIs, not point estimates.** If the CI straddles
  zero it is a tie, and ties do not ship.
- **A tie at one point on a curve is not a tie between curves.** Blur
  augmentation and hottest-voxel SBRs both tie at sigma=0 and win under shift.
  When CV cannot see the property being changed, build the instrument.
- **Decorrelation earned by weakness is worthless.** Sagittal was the most
  decorrelated stream ever built here (0.61) and drew zero weight; MedicalNet's
  correlation *rose* 0.757 to 0.821 as it improved. A stream must be different
  *and* strong.
- **Check a published recipe's constants against our own geometry.** Six slices
  covered a fifth of this striatum (0.81 auc); thirty covered it (0.95). The
  same mistake sank the multi-template work. The check takes 90 seconds.
