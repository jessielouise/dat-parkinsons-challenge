# Roadmap

Live working notes. What is left to try, what has been ruled out, and why.

## Status, 2026-08-12

**Shipped** (`submission.zip`, smoke-tested in the container): three streams at
0.25 / 0.15 / 0.60 -- 42 hand-built features, a 3D CNN on the 1.5mm striatal
grid, a 2D maximum-intensity slab with 2/2/3 blocks trained across six
simulated acquisition spacings.

    CV                0.2437 / 0.9638 auc
    honest CV         0.2495              (CV + the measured +0.0058 selection bias)
    board (sub 4)     0.2657 / 0.9542 auc, rank #14 -- shipped 2026-08-12
    offset            +0.0162             (honest CV to board, and it grows with CV)

Competition closes 2026-09-16. Submissions 1/day and 3/week; smoke tests 3/day
and free.

**Quote 0.2495, not 0.2437.** The offset converts a CV number into a board
expectation without spending a submission -- but it is not constant. It was
0.0139 at sub 3 and 0.0162 at sub 4, so it grows as CV improves. Discount CV
log-loss gains by ~40% when projecting; auc gains transfer 1:1.

### What is finished

- **Hygiene.** Fold structure, center fingerprinting, clip selection,
  calibration for shift, and selection bias are all measured. Nothing left
  there moves the number.
- **The CV-to-leaderboard gap.** Decomposed: 30% our own selection bias, 0%
  resolution shift, 70% a genuine population difference. Internal validation
  cannot simulate the test set, so gains must come from discrimination.
- **The tuning surface.** Epochs, depth, width, clip, feature count and stream
  composition audited and at a local optimum.
- **The fourth-view search.** Six attempts, none contributing, one rule
  explaining every failure. The last of them (a pretrained mobilenetv3 at 0.9554
  auc) was strong enough to qualify and still added exactly nothing nested,
  which settles that correlation and not strength was always the constraint.
- **Improving the slab in isolation.** Seeds, geometric TTA and label smoothing
  all move the slab's own number and none of them move the blend. The blend
  already supplies both the averaging and the calibration.

### Honest read

Three independent routes now reach the same conclusion: the striatal signal in
this data is close to fully extracted. More views correlate, more resolution is
interpolated, more capacity and more epochs overfit. The classical features, the
3D CNN and the slab are reading the same thing three ways and the ensemble
already has it.

A fourth route now says something stronger, and it is measured rather than
inferred: **the residual errors are mostly scans whose image does not match
their label.** See "The ceiling on this label set" below. The practical
consequence is that the ensemble is within about 0.005-0.01 auc of everything
this label set can reward, and the remaining ideas are worth roughly a tenth of
that.

That was written before submission 4, which was the informative event it was
waiting on. The answer: the gap **widened**, 0.0139 to 0.0162, while the auc gap
held exactly constant at 0.0096. See "Submission 4" below. Discrimination
transfers perfectly and confidence does not, which is the sharpest statement of
where the remaining board loss lives.

## The log-loss budget, 2026-08-17

Measured by `scripts/loss_budget.py`, after the idea list emptied. The question
was how much room any remaining idea could possibly have, rather than which idea
to try next.

Log loss splits into what the ranking forces and what confidence adds. The first
is bounded by degrading our out-of-fold ranking with noise until its auc matches
a target, then fitting isotonic *in sample* -- optimistic by construction, so it
is a true lower bound.

    auc      best possible log loss
    0.9632   0.2298
    0.9617   0.2364
    0.9551   0.2541
    0.9516   0.2645

Board sub 4 is 0.2657 at auc 0.9542, where the floor is about **0.2579**.

**Calibration headroom is at most 0.0078, and really less** -- the floor is
optimistic. That is the entire budget for every calibration idea combined, and
it explains why the recent run of ties and small losses is not bad luck: most
ideas were competing for less room than the noise in the measurement.

The other direction is worse:

    top-5  (0.2560)  needs auc 0.9568   (+0.0026 on the board)
    podium (0.2482)  needs auc 0.9573   (+0.0031)

Both need auc the label ceiling says is not there. So the honest budget is
**calibration only, worth up to 0.0078, landing around 0.258 and roughly #8-10**.

### What this makes the next submission

Temperature is the one lever with evidence behind it and it has never been
scored. The 3-centre/4-centre experiment is the strongest result in the repo:
unseen centres cost 0.001 auc and +0.056 log loss, so ranking survives and
confidence collapses, and the optimal temperature came out above 1 in every
split. The board shows the same asymmetry -- auc gap constant at 0.0096, log-loss
gap growing.

Two outcomes, both worth the slot:

- **~0.258-0.262** -- unseen-centre evidence was right, and the next submission
  raises the temperature toward the measured 1.40.
- **~0.268** -- seen-centre evidence was right, calibration is dead, and 0.2657
  is the practical ceiling.

### A packaging trap worth remembering

`submission.zip` on disk was built at 12:44 and the temperature commit landed at
17:36, so the bundle contained **no temperature at all** -- submitting it would
have silently re-run submission 4 and answered nothing. The zip is gitignored,
so `git status` being clean says nothing about whether the bundle is current.
**Rebuild before every submission and check the config inside the zip**, not the
config in the working tree.

## The ceiling on this label set

Measured 2026-08-12 by `scripts/label_ceiling.py`, after label smoothing and
geometric TTA joined the list of things that improve a stream and do nothing for
the blend. The question was the one that had been deferred all project: is the
residual the model's fault or the labels'?

**60 scans (4.4%) are called wrong by all three streams at once.** That is 38%
of the 157 errors at threshold 0.5. They are not borderline -- 52 of 60 sit past
0.7 confidence -- and they are spread evenly across all seven centers (2.0% to
7.7%), which is what a label problem looks like and not what an acquisition
artifact looks like.

Three streams agreeing is suggestive but not sufficient, since they correlate
0.88-0.92 and can be wrong together for a shared reason. So the set was checked
against a marker that is not a model output: worst-side putamen SBR, the
standard clinical quantitative discriminator.

    group                                 n    mean  median
    normals, classified right           593   0.990   0.966
    pathologic, classified right        709   0.562   0.548
    unanimous error, labelled path.      38   0.942   0.916
    unanimous error, labelled normal     22   0.506   0.589

**The 38 scans labelled pathologic that every stream reads as normal are
statistically indistinguishable from confirmed normals** (Mann-Whitney p=0.30)
and utterly distinct from confirmed pathologic scans (p=2e-13). 37 of the 38 sit
inside the normal population's 5-95 percentile band. Their images carry no
dopaminergic deficit, so no model reading the image can classify them. The 22 in
the other direction mirror it at SBR 0.506, essentially the pathologic mean.

38 of 747 pathologic-labelled scans is 5.1%.

**The labels are expert reads, not clinical diagnoses** (README, from the
competition documentation), and the organizers state that roughly **one in five
DaT exams is genuinely hard to interpret**. So these are reader disagreements,
not SWEDDs -- a SWEDD is a clinical-diagnosis-versus-scan mismatch, and here the
label *is* the scan read. An earlier draft of this section read the 5.1% as
matching the published SWEDD rate; that was a coincidence, not corroboration.

The ceiling argument does not depend on which it is, and is if anything firmer
this way: it now rests on the organizers' own statement about label reliability
rather than on an analogy to a different phenomenon. A scan whose SBR sits
squarely in the normal range and whose label says pathologic is a scan where the
image cannot support the label, whoever produced it.

**What this prices the target at.** Flipping the 60 worst-loss labels yields auc
0.9903, and there are exactly 60 unanimous errors -- the same population. So
0.99 on this dataset is arithmetically equivalent to resolving 60 image-label
mismatches that cannot be resolved from the image. The achievable ceiling here
looks like **0.96-0.97**, and the shipped model at 0.9638 CV is already on it.

**One caveat, stated rather than buried.** The unanimous-error set is partly
selected by a model that consumes SBR features, so 4.4% is not an unbiased
mismatch rate; the SBR values themselves are an absolute reference and are not
affected by that. (The second caveat, label provenance, is now resolved above.)

**The consequence worth sitting with.** Optimising further against these labels
means training the model to reproduce clinical misdiagnosis. A meaningful share
of those 60 are cases where the model is right and the label is wrong, which is
exactly where a DaT model earns its keep for a patient. Chasing 0.99 here would
be chasing agreement with the error.

Getting past this needs a different label set, not a better model:

- **PPMI** has DaT-SPECT with multi-year clinical follow-up, which is an
  outcome rather than a read and so is not bounded by reader agreement.
- **Reframe to conversion or progression**, where the model can beat the read
  instead of imitating it.

Neither is available inside this competition. Both are available afterwards.

### Calibration is exhausted too -- DONE, three ways, all ties

If discrimination is at ceiling, the remaining board lever would be confidence:
log loss can improve on cases you cannot rank, by being right about how unsure
to be. Measured 2026-08-12, and there is nothing there.

**Stream disagreement is a strong hardness signal and already priced in.** Error
rate across disagreement quartiles runs 1.2%, 1.2%, 10.0%, 33.7%. But the blend's
mean prediction already tracks the observed rate in each: 0.812 vs 0.809, 0.563
vs 0.562, 0.352 vs 0.321, 0.529 vs 0.501. Shrinking toward the base rate as a
function of disagreement is monotonically worse; a disagreement-conditioned
logit temperature optimises at exactly b=0.

**A hedge against the population gap was refuted.** The reasoning was that a
known +0.013 harder test population should reward more conservative confidence
than CV selects, in the same "tie at native, wins under shift" shape that
shipped three times. Under the held-out-center protocol all seven centers
independently choose T=0.9 -- *sharpen*, not hedge. The model is slightly
under-confident even on a center it never saw.

**And the sharpening is too small to ship.** T=0.9 is a clean broad interior
optimum (0.6-1.0 grid: 0.2641, 0.2577, 0.2526, 0.2490, 0.2464, 0.2447, 0.2439,
0.2440, 0.2447) worth 0.0008, with a paired CI of [-0.0037,+0.0039]. Nested
per-center selection lands at 0.2444. Clip 0.0 is chosen by every center over
the shipped 0.005, worth 0.0001. All below the noise floor and all far below the
+0.0058 selection bias that choosing them would incur.

**A tempting artifact, recorded so it is not rediscovered.** Fitting isotonic
regression in-sample gives 0.2281, which looks like 0.0166 of calibration
headroom and is entirely overfitting. Fitted honestly -- on six centers, applied
to the seventh -- isotonic scores **0.2612**, clearly worse. Platt gives 0.2484
(+0.0036, tie), temperature 0.2444 (-0.0004, tie). The shipped configuration is
the optimum and there is no recalibration headroom at all.

### Submission 4, and what it recalibrated -- 2026-08-12

Shipped the deep-slab model. **0.2657 / 0.9542, rank #14** (from #16). Predicted
0.263 from honest CV 0.2495 plus the 0.013 offset; missed by +0.0032. **The
offset at this level is 0.0162, not 0.0130 -- it grew as CV improved.**

The decomposition is the useful part, and needed two submissions at different
performance levels to become visible:

                     sub 3     sub 4    transferred
    CV auc          0.9622    0.9638        +0.0016
    board auc       0.9526    0.9542        +0.0016
    auc gap         0.0096    0.0096              --
    CV log loss     0.2498    0.2437        -0.0061
    board log loss  0.2695    0.2657        -0.0038

**The auc gap is exactly constant at 0.0096 across both, and auc gains transfer
1:1.** Discrimination improvements move the board by precisely what CV says.

**Log-loss gains transfer at about 62%.** The missing 38% is calibration: the
same confidence costs more on a harder population, so part of every log-loss
gain evaporates in transit. Future board projections should discount CV log-loss
gains by ~40%.

Applying that discount: N6 is 0.0012-0.0025 on the board. **N2 has since been
measured and is worse, not better** (see below), so it contributes nothing.

That leaves N6 as the only live item, worth about 0.002, putting 0.2657 at
roughly 0.264 -- one place, maybe two. **Top-10 is no longer the honest target;
#12-#14 is.** The podium needs 0.0175 on the board and nothing measured comes
close. Every idea on the 2026-08-09 list has now been tested.

### What this means for the board, which is scored on log loss

The label ceiling bounds auc directly and log loss only indirectly, and those
are not the same conclusion. **The gap to first place is comparable to the total
remaining headroom**, so marginal gains that are irrelevant to a 0.99 auc target
are decisive for the standing:

    current best board entry            0.2695
    built but unsubmitted, expected     ~0.263
    first place                         ~0.2552
    gap remaining after submitting      ~0.008

Against that 0.008: submitting is worth ~0.006 and needs no new work, N6 fold
ensembling 0.002-0.004, N2 geometry-conditioned blending 0.002-0.005 with
selection-bias risk. Discrimination and calibration are both measured at zero.
First place is reachable, but only by stacking small verified gains -- which is
the opposite of the advice that follows from the auc ceiling, and the two were
briefly conflated here.

## The strategy, and the evidence it worked

Submission 3 (2026-08-07) landed at **#15, 0.2695 log loss / 0.9526 auc**, from
#35 and 0.3420 / 0.9261. The important number is not the rank:

| | sub 2 | sub 3 |
| --- | --- | --- |
| CV log loss | 0.2736 | 0.2498 |
| leaderboard | 0.3420 | **0.2695** |
| gap | +0.068 | **+0.020** |
| CV auc | 0.9516 | 0.9622 |
| leaderboard auc | 0.9261 | **0.9526** |
| gap | -0.026 | **-0.010** |

Cross-validation improved by 0.024. The leaderboard improved by 0.073, three
times as much. The model did not simply get better -- it got better at
*transferring*, which is what the whole robustness line was aimed at.

Every one of the three changes responsible was a **tie under ordinary
cross-validation**: blur augmentation, hottest-voxel SBRs, and the
multi-resolution slab. Shipping them rested entirely on the stress test showing
they won under simulated shift. Applying "ties do not ship" mechanically would
have left all three out and left us at #35.

That is the strongest evidence available for how to spend the remaining weeks:
**measure robustness explicitly, and do not let a tie at sigma=0 decide.**

The transfer gap is now 0.010 auc, down from 0.026, so raising CV and closing
the remainder are finally comparable in value. Podium is 0.957-0.960 auc
against our 0.9526; first place is 0.0143 log loss away.

Leave-one-center-out on our own data still shows no drop (0.9370 against 0.9357
5-fold), so internal splits remain unable to simulate the test centers. The
stress test is the substitute and it has now been validated against reality.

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

### 2. Calibrate for the expected shift -- DONE, no-op, and informative

Re-scoring the shipped blend across simulated acquisition spacings
(`scripts/calibrate_for_shift.py`):

    spacing   log loss     auc
       2.00     0.2506  0.9621
       2.46     0.2495  0.9619
       3.00     0.2487  0.9622
       3.50     0.2524  0.9608
       3.90     0.2500  0.9617
       4.42     0.2535  0.9604

The whole range spans 0.005 log loss and 0.002 auc. Re-optimising the weights
and clip at each operating point moves them barely at all -- 0.30/0.15/0.55 at
native, 0.30/0.10/0.60 at 3.0mm, 0.25/0.15/0.60 averaged -- and every variant
lands within 0.002 of what is already shipped. Nothing to fix.

**Which rules out resolution shift as the remaining explanation.** Locating the
leaderboard on this curve now fails: both submissions map off the end of it,
because the curve never rises far enough to reach the observed +0.020 offset.
The robustness work closed that channel and a gap of the same size survived it.

With auc also falling (CV 0.9622 to 0.9526) and prior shift being unable to move
auc, the residual is genuine discrimination loss on the test population --
neither miscalibration nor acquisition physics. That promotes items 4 and 5.

### 3. Seed ensembling -- DONE, tie

Three seeds on the slab improved it standalone (0.2749 -> 0.2726) but the blend
did not move: 0.2515 -> 0.2516, CI [-0.0026,+0.0028]. The blend already averages
three streams, so within-stream averaging has little left to remove. Not
shipped; it would triple the slab weights in the zip for nothing.

### 4. Accumulated selection bias -- DONE, real, +0.0064

Grouped CV already fits each model without the center it scores, so
model-fitting bias was never the issue. The untested bias was in everything
chosen *from* those out-of-fold predictions -- blend weights, clip bound --
using data that includes every center then evaluated on.

Nesting that selection (choose on the other centers, apply to this one) gives:

    pooled, nested selection   0.2565   auc 0.9599
    pooled, in-sample          0.2501   auc 0.9622
    selection bias            +0.0064   CI [+0.0036,+0.0092]

Significant, and **33% of the 0.0197 CV-to-leaderboard gap**.

**Quote 0.2565, not 0.2498.** Everything reported before this was ~0.006
optimistic.

Two details matter for what we ship. The weights are stable -- five of seven
centers independently choose exactly (0.3, 0.15, 0.55) -- so the shipped
configuration is well supported and does not change. And the bias concentrates
in the largest center: excluding 2.46 (n=528, 39% of the data) swings the choice
to (0.4, 0.25, 0.35), which costs 0.011 when applied back to it.

Confirmed by the full rebuild (`scripts/full_holdout.py`), which retrains all
three streams from scratch per center rather than reusing fold models:

    pooled honest   0.2564   auc 0.9601
    pooled cv       0.2506   auc 0.9621
    total bias     +0.0058

Almost exactly the blend-weight figure, so retraining every stream added
nothing beyond it. **The bias lives in the blend-weight choice, not in the
models.** Per-center deltas do not track data loss either -- 3.9 lost 24% of
the training set and moved +0.0007, 3.3 lost 3% and moved +0.0123 -- so these
are bias and noise rather than starvation.

Still a lower bound in principle: the feature set, architectures, epoch counts
and slab geometry were chosen against this CV and cannot be re-derived without
redoing the project seven times. But since the full rebuild found no more bias
than the cheap nested test, that residual is probably small.

### The gap, decomposed

    CV 0.2506  ->  honest 0.2564  ->  leaderboard 0.2695
               +0.0058 bias       +0.0131 unexplained

30% selection bias. 0% resolution shift. **70% is a genuine population
difference**: the test centers are harder or otherwise unlike any of our seven,
and no amount of internal validation can simulate them. Expect roughly
honest-CV + 0.013 on future submissions.

### 5. Diagnose the residual

- A constant-probability submission measures test prevalence exactly, which
  separates prior shift from genuine difficulty. Diagnostic only -- hard-coding
  a leaderboard-derived intercept would breach the reproducibility clause. Note
  it cannot explain the AUROC drop, only the log-loss one.
- Center 3.3 has five scans carrying 74% of its loss. If the test set contains
  more of that kind, it would show up exactly like this.

### 6. Capacity -- DONE, depth helps, width does not

The small-model constraint was set because 1362 volumes overfit, and that was
correct at the time. It predates the robustness instruments, so it was worth
retesting: what made capacity dangerous here was overfitting to *acquisition*,
which the stress test now detects and multi-resolution training actively
prevents.

    config                      params      auc   log loss
    16/32/64  blocks 1,1,2        151k   0.9569     0.2783
    24/48/96  blocks 1,1,2        339k   0.9551     0.2836
    32/64/128 blocks 1,1,2        602k   0.9539     0.2831
    16/32/64  blocks 2,2,3        248k   0.9594     0.2730
    16/32/64/128 blocks 1,1,2,2   677k   0.9538     0.3150

Every width increase hurt. More residual blocks at unchanged channel width
helped -- more representational depth without the parameter growth. The extra
stage was worst of all.

The gate was the stress test, since a deeper model learning scanner texture is
exactly the failure this guards against. It did not happen: deeper wins at every
simulated spacing (0.2730/0.2632/0.2621/0.2650 against
0.2783/0.2701/0.2683/0.2696) with the same negative degradation.

Blend 0.2501 -> 0.2437, auc 0.9621 -> 0.9638, CI [-0.0116,-0.0013]. Shipped.

### 7. Audit of decisions made early -- DONE, one win, everything else confirmed

The capacity result raised a general question: which other settings were chosen
for reasons that have since dissolved? Six were re-tested.

Free, from existing predictions -- all confirmed:

- **clip 0.005**: costs 0.0005 against 0.000, within noise. The insurance
  rationale still holds. Unchanged.
- **the 3D CNN stream**: dropping it costs +0.0033, CI [-0.0012,+0.0084], a tie
  now that the slab is far stronger and they correlate 0.92. Point estimate
  favours keeping and it costs nothing, so it stays -- but it is no longer
  clearly earning its 0.15.
- **the 42 features**: no feature has zero splits. Nothing to prune.

On GPU -- all confirmed, and one hypothesis refuted:

    slab blocks 3,3,4 @80     0.9592 / 0.2801   worse than 2,2,3 (0.9594/0.2730)
    slab 2,2,3 @160 epochs    0.9485 / 0.4008   much worse than @80
    3D CNN @100, blur+resample 0.9349 / 0.3977  worse than @40 (0.9397/0.3155)

The 40-epoch cap on the 3D CNN was the best candidate for a dissolved
constraint: it was set when only mirror-and-shift augmentation existed.
Augmentation did help at 100 epochs -- 0.9249/0.4295 originally against
0.9349/0.3977 now -- but recovered only about a third of the penalty, and 40
still wins comfortably. **The cap is genuine, not stale.**

blocks 2,2,3 is a real local optimum rather than a lucky point: 1,1,2 is worse
and 3,3,4 is worse.

So the "old constraints may have dissolved" pattern was right once (capacity)
and wrong twice. Epochs, depth, width, clip, feature count and stream
composition are all now confirmed at a local optimum. Further gains need
something structurally new rather than tuning.

### N7. ImageNet-pretrained 2D backbone on the slab -- DONE, FAILED

The reasoning that motivated it: every model here is trained from scratch on
1362 volumes from seven scanners, so its low-level features are free to encode
those scanners' texture, and the board says exactly that costs us -- auc 0.9638
cross-validated against 0.9542 on the test centers, a gap constant across two
submissions. Pretrained early layers are fitted to millions of natural images
and to none of our scanners. And unlike MedicalNet (3D, CT/MR to SPECT), the
slab is already a 72x72 image, which is what a 2D backbone consumes.

    model                        params   log loss     auc   corr w/ slab
    SlabNet (shipped)              248k     0.2751  0.9589             --
    mobilenetv3_small_100 pre      1.5M     0.3821  0.9554         0.9508
    resnet18 pretrained           11.2M     0.3047  0.9512         0.9512
    resnet18 random init          11.2M     0.2936  0.9468             --

**Pretraining works and cannot be used.** The random-init control is what makes
that statable: same architecture, same schedule, +0.0044 auc from ImageNet
weights alone. The effect is real. It is also swamped, because auc is monotone
*decreasing* in model size across all four rows -- 0.9468, 0.9512, 0.9554,
0.9589 -- which is the capacity audit's finding arriving by a new route.

**And correlation closes it regardless of capacity.** As a fourth stream the
pretrained resnet18 drew exactly zero weight at every point tested. mobilenetv3
did draw w=0.10 in-sample for 0.0005, which is below the ~0.001 retrain noise
floor; the paired CI is [-0.0023,+0.0011], and nesting the weight choice per
center takes it to **exactly +0.0000**. That 0.0005 was the selection bias.

**Why this is the most informative fourth-view failure of the six.** Every
previous one could be dismissed as too weak -- extrastriatal 0.60 auc, sagittal
0.80, MedicalNet 0.90, against members at 0.94-0.96. mobilenetv3 at 0.9554 is
squarely in range and still contributes nothing, because it correlates 0.95 with
the slab. Strength was never the binding constraint; correlation was. A
different encoder reading the same slab is the same information, which is the
polar-unwrapping lesson restated with a far stronger model.

### A. Rotation-corrected registration -- DONE, unnecessary

`register_to_template` corrects translation only, and the fuzz test found a
15-degree oblique affine moving a single scan's probability by 0.132. With the
dataset spanning ten centers and our data covering seven, an unseen site's head
positioning convention looked like a candidate mechanism for the transfer gap.

Measured with `scripts/rotation_stress.py` -- rotate the registered volumes and
re-score with the shipped fold models:

    rotation   log loss      auc
        0d       0.2730   0.9594
        3d       0.2714   0.9589
        6d       0.2753   0.9586
       10d       0.2758   0.9585
       15d       0.2812   0.9573

15 degrees costs +0.0082 and 0.002 auc. **Rotation is already handled, by
augmentation rather than by registration**: `augment2d` trains the slab with
+-8 degrees of affine rotation, so it learned the invariance instead of relying
on the registration to remove it.

The 0.132 from the fuzz test was a *single-scan* prediction shift and was
over-read here as a performance claim. Individual predictions move under
rotation; they do not move systematically toward error, so aggregate loss barely
responds. Those are different quantities.

### C. Preprocessing-diverse streams -- DONE, and it closes the fourth-view search

Every stream shares one preprocessing pipeline, so six failed fourth views were
all different encoders reading identical input -- the same information, which is
why they correlated 0.87-0.95. A *mean* projection instead of the maximum is
genuinely different information: max keeps the striatal peak, mean integrates
the whole column including background, and they discard different things.

    stream                     log loss     auc   corr w/ max slab
    slab, max (shipped)          0.2730  0.9594                 --
    slab, mean                   0.3859  0.9112             0.8304

**It is the most decorrelated candidate ever produced here** -- 0.83 against
0.87-0.95 for everything before it, and the mechanism is exactly the one the
rule predicts. It still draws zero weight, in-sample and nested, because 0.9112
is too far below the members.

**Together with the pretrained backbone this closes the search.** The two
failures bracket the requirement from opposite sides: mobilenetv3 had the
strength (0.9554) and not the independence (0.95); the mean projection has the
independence (0.83) and not the strength (0.9112). A fourth stream needs both
>=~0.94 auc and <=~0.9 correlation, and seven attempts have each missed exactly
one.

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
| polar unwrapping (4th view) | 0.9328 auc, zero weight; **correlates 0.87-0.91, not decorrelated at all** |
| extrastriatal signal | 0.6016 auc, zero weight; **correlates 0.15-0.20 -- genuinely independent and nearly empty** |
| label smoothing (N4) | +0.0124 worse in the blend; the blend is already a calibration stage |
| geometric TTA (N5) | wins standalone at every spacing, ties in the blend everywhere |
| geometry-conditioned blend (N2) | +0.0082 nested; per-group weights are noise, not geometry |
| ImageNet-pretrained backbones (N7) | pretraining is real (+0.0044 auc) and swamped by capacity; correlates 0.95 with the slab |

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
- **Independence without signal is worth nothing, and the threshold is high.**
  Three streams now bracket it: extrastriatal at 0.60 auc and correlation
  0.15-0.20 (essentially independent), sagittal at 0.80 auc and 0.61,
  MedicalNet at 0.90 auc and 0.82. All three drew exactly zero weight against a
  blend whose members sit at 0.94-0.96. A candidate needs to be close to the
  existing streams in strength before its independence buys anything.
- **Strength was never the binding constraint on a fourth view; correlation
  was.** Five failures were dismissible as too weak (extrastriatal 0.60 auc,
  sagittal 0.80, MedicalNet 0.90). A pretrained mobilenetv3 at 0.9554 sits
  squarely among the members and still contributes exactly nothing nested,
  because it correlates 0.95 with the slab.
- **Decorrelation comes from different information, not different
  parameterization.** Polar unwrapping changes how the striatum is described
  completely -- radius and angle instead of x and y -- and correlates 0.87-0.91
  with the existing streams, exactly like everything else. The slab decorrelates
  because projecting through z genuinely *discards* information and changes the
  noise model; re-describing the same plane does not. A candidate fourth view
  should be asked what information it removes or adds, not how differently it
  looks at the same thing.
- **A change to one stream must be measured in the blend, never standalone.**
  Four results now say the same thing, and the fourth was paid for on the board:
  seed ensembling, geometric TTA and label smoothing all improved the slab's own
  log loss while the blend took nothing from the first two and lost on the third
  -- and **fold ensembling was measured standalone, shipped, and cost +0.0066**.
- **Anything that changes a stream's confidence scale breaks the blend.** The
  weights and the clip are fitted against the streams' output distributions, so
  a member that is systematically less confident arrives miscalibrated no matter
  why. Label smoothing shrinks logits deliberately and cost +0.0066; fold
  averaging shrinks them incidentally, by 6.1%, and cost +0.0066. Check the
  logit spread of any replacement stream against the one it replaces. Within-stream
  variance reduction is already supplied by having three streams, and
  within-stream calibration is already supplied by the fitted weights and clip.
  The blend is not a passive consumer of better members.
- **A control must match the shipped recipe, and the script defaults do not.**
  `train_slab.py` defaults to 40 epochs; the shipped slab trains for 80. A
  smoothing run launched without `--epochs` was compared against the 80-epoch
  baseline and reported twice the true penalty, and its stress-test curve came
  out backwards -- it read as "smoothing decays faster under shift" when at
  matched epochs it wins at every spacing. Verify a baseline replica correlates
  with the shipped stream (0.9998 here) before trusting any comparison to it.
- **Measure inference-time changes by re-scoring saved weights.** Training here
  is not bit-reproducible -- cuDNN's convolution backward is nondeterministic,
  so the same seed gives different weights. A retrain-to-compare mixes the
  change with a fresh draw of seed noise, which on this slab is worth ~0.002 and
  was half of N5's apparent gain.
- **Check a published recipe's constants against our own geometry.** Six slices
  covered a fifth of this striatum (0.81 auc); thirty covered it (0.95). The
  same mistake sank the multi-template work. The check takes 90 seconds.

## New ideas, 2026-08-09

Written after five failed fourth views, a flat tuning surface, and the gap
decomposition. Ordered by expected value, with the reasoning that generated
each rather than a generic list.

The constraint that shapes all of them: **a new stream must approach the
existing ones in strength before its independence buys anything** (extrastriatal
at 0.60 auc and correlation 0.18 drew zero weight). So the productive move is no
longer "add a stream" -- it is "give an already-strong model information it
currently cannot see", or "use information at blend time that we are throwing
away".

### N1. Multi-channel slab -- DONE, FAILED, and it corrects the reasoning

    stream                     log loss     auc
    1-channel slab (shipped)     0.2730  0.9594
    2-channel (+ coronal)        0.3082  0.9536

Swapping it into the blend costs 0.015 (0.2442 -> 0.2595). Adding it as a
fourth stream gains 0.0005 at weight 0.1, which is noise for another weights
file. Not shipped.

**The analogy that justified it was wrong.** The argument was: this is like the
morphology features, which paid off by giving a strong model a measurement it
lacked. But those features feed a gradient-boosted tree, which can decline an
unhelpful input essentially for free -- it never splits on it. A CNN's first
convolution must process every channel, and capacity is shared across them.
Feeding it a weaker plane (coronal alone 0.9369 against transversal 0.9569)
does not add a fact available on demand; it splits a fixed budget across two
signals of unequal quality and spends capacity learning to suppress one.

**"Add information to a strong model" is only cheap when the model can decline
the information.** For trees, adding is nearly free. For a fixed-capacity CNN,
every channel is a tax.

Original reasoning, kept for the record:

Coronal as its own stream tied and was dropped. But a 2D transversal slab
structurally cannot represent z-extent -- it projects that axis away entirely --
and coronal is exactly the view that carries it. Feeding both as two channels of
the shipped SlabNet gives the strongest model the one thing it is blind to,
rather than asking a weak model to be independent.

This is the same shape as the morphology features (-0.054), which worked by
giving an existing strong model a measurement it lacked, not by adding a model.

Cheap: SlabNet already takes `in_channels`, used by the polar experiment.

### N2. Condition the blend on scan geometry -- DONE, FAILED badly

**The premise is false: optimal weights do not vary with spacing.** In-sample
per-group optima, (classical, cnn, slab):

    spacing     n    weights              in-sample gain
      -1.0     89    0.75 / 0.05 / 0.20          +0.0244
      1.47     25    0.45 / 0.00 / 0.55          +0.0089
       2.3    207    0.15 / 0.25 / 0.60          +0.0018
       2.4    149    1.00 / 0.00 / 0.00          +0.0371
      2.46    528    0.00 / 0.15 / 0.85          +0.0070
       3.3     39    0.00 / 0.35 / 0.65          +0.0252
       3.9    325    0.20 / 0.50 / 0.30          +0.0069

No monotone relationship of any kind, and the hypothesis -- that the slab
deserves more weight on coarse scans, where projection suppresses noise -- has
the finest spacing at 0.55 and the coarsest at 0.30, with 0.85 in the middle.
The decisive pair is 2.4 and 2.46: nearly identical acquisitions, 149 and 528
scans, choosing opposite extremes (1.00/0/0 against 0/0.15/0.85). That is noise,
not geometry.

**Nested, the apparent gains invert.** Choosing the spacing-to-weight mapping on
six centers and applying it to the seventh:

    shipped fixed weights           0.2447
    spacing-conditioned, linear     0.2529   +0.0082  CI [+0.0014,+0.0153]
    spacing-conditioned, nearest    0.3040   +0.0593  CI [+0.0402,+0.0797]

Both clearly worse. Nearest-spacing is catastrophic because transplanting one
group's noisy weights onto an unseen center is actively harmful; the linear form
is worse by less only because it smooths most of the noise away, and what
survives still costs 0.008.

**This is the selection-bias warning made concrete.** Item 4 measured +0.0058 of
bias from choosing three weights once. N2 chooses them per spacing group, and
the cost scales accordingly. Note also that `infer_center` groups on `zoom_x`,
so conditioning the blend on spacing is very nearly conditioning it on center --
N2 was per-center weights wearing a legitimate-at-test-time disguise, and per
item 4 five of seven centers agree on the same weights anyway.

Blend weights are fixed, but the full holdout showed the optimal weights differ
per center -- (0.3,0.15,0.55) for five centers, (0.4,0.25,0.35) when 2.46 is
excluded, (0.2,0.2,0.6) for 2.4. Some of that is noise, but some may be real:
the slab may deserve more weight on coarse scans where projection suppresses
noise, and less on fine ones.

Critically, **voxel spacing and matrix size are observable at test time**, per
scan, with no leakage. A blend whose weights are a function of spacing is
legitimate and reproducible under the per-sample independence rule.

Risk: this is exactly where selection bias lives (+0.0058 measured, all of it
from weight choice). Must be nested per center or it will look better and
transfer worse. Any gain under 0.006 should be treated as unproven.

### N3. Slab from the fine grid -- DONE, tie

The slab projects the 2mm coarse volume. A 1.5mm cache already exists and is
used by the 3D CNN. Projecting *that* gives the strongest stream ~1.8x the
in-plane detail for free, and the multi-resolution machinery already handles the
robustness question this raises.

Cheap and untried. The reason it was never tried is simply that the slab was
built before the fine cache mattered.

**Result: tie.** 0.2733 / 0.9583 against the coarse slab's 0.2730 / 0.9594.
Swapping it into the blend is slightly worse (0.2453 against 0.2442); running
both slabs together gives 0.2419, which is -0.0023 with CI [-0.0065,+0.0016] --
a tie, for the price of a second weights file.

The two correlate **0.9761**, so the finer grid did not produce a meaningfully
different model. Consistent with the obvious explanation: native spacings run
1.47-4.42mm and a large share of scans sit near 3.9mm, so 1.5mm detail is
mostly interpolated rather than measured. There was no extra information to
find.

Geometry was matched carefully so this measured resolution and not something
else: 40 slices at 1.5mm to equal 60mm of thickness, an explicit volume-centre
override because the ROI masks live in the 2mm frame, and base spacing 1.5 for
the multi-resolution round trips.

### N4. Label smoothing -- DONE, FAILED (and first measured wrong)

eps=0.05 on the shipped slab (2/2/3 blocks, multi-resolution).

**The first measurement was confounded and is corrected here.** The shipped slab
trains for 80 epochs; `train_slab.py` defaults to 40, and the first smoothing run
was launched without `--epochs`. So a 40-epoch smoothed model was compared
against an 80-epoch baseline, and the reported penalty was roughly twice the
real one. Controls at matched epochs:

    variant                epochs  smoothing   vs base blend
    slab_e80ctl (replica)      80         --        +0.0009
    slab_e40ctl                40         --        +0.0063
    slab_ls80                  80       0.05        +0.0066
    slab_ls  (first reported)  40       0.05        +0.0124

The two costs are close to additive, and half of what was attributed to
smoothing was the missing epochs. `slab_e80ctl` correlates **0.9998** with the
shipped slab, which is what confirms the baseline's epoch count rather than
assuming it; its +0.0009 also puts the retrain noise floor in the blend at about
0.001, lower than the 0.002 estimated from standalone scores.

**The verdict survives the correction.** At matched 80 epochs, smoothing costs
**+0.0066 with CI [+0.0034,+0.0097]** -- still clearly worse, and
re-optimising the weights recovers none of it (0.2513 at 0.25/0.20/0.55).

**But the mechanism does not, and the stress test says the opposite of what was
first recorded.** The confounded gate appeared to show smoothing leading at the
two finest spacings and trailing from 3.0mm out, and that was written up as "the
benefit shrinks as the shift grows, the opposite of the prediction". At matched
epochs it wins at *every* spacing, with auc equal or better throughout:

    spacing   plain 80ep   smoothed 80ep
       2.00       0.2751          0.2670
       2.46       0.2689          0.2625
       3.00       0.2645          0.2596
       3.30       0.2657          0.2604
       3.90       0.2634          0.2585
       4.42       0.2660          0.2608

So smoothing genuinely improves the slab, everywhere on the acquisition curve,
and costs 0.0066 in the blend anyway. That is not a separate failure mode from
N5 and item 3 -- it is the same one. Seeds, geometric TTA and label smoothing
all improve the stream on its own terms; the blend takes none of it, and takes
smoothing worst because the fitted weights and clip already do that job.

**Why it fails: the blend is already a calibration stage.** The weights and the
clip are both fitted on out-of-fold predictions. Smoothing shrinks the slab's
logits toward zero before that stage ever sees them, so a fitted calibrator
re-solves around an already-damped input and the ensemble ends up
underconfident. Calibrating a member of a calibrated ensemble double-counts,
and at 0.60 weight the slab is where it costs most.

### N5. Geometric test-time augmentation -- DONE, tie

Seven views (native, +-6 degrees, +-0.04 shift in x and y), each mirrored, so 14
passes instead of 2.

**The asymmetry argument was right.** Resolution TTA failed because blur only
ever removes information, so every extra view is strictly worse than the
observed scan. Rotations and shifts bracket the observation instead, and they
behave accordingly -- geom TTA beats the mirror at every simulated spacing, with
auc flat to fractionally up:

    spacing      mirror       geom
       2.00      0.2730     0.2669
       2.46      0.2671     0.2630
       3.00      0.2632     0.2604
       3.50      0.2637     0.2614
       3.90      0.2621     0.2604
       4.42      0.2650     0.2639

**And it buys nothing in the blend.** At the shipped weights, native 0.2447 ->
0.2435, CI [-0.0026,+0.0002], a tie. Across the whole acquisition range the
blend curve is flat -- -0.0012, -0.0004, +0.0001, -0.0002, +0.0004, +0.0003 --
averaging **-0.0001 with CI [-0.0015,+0.0012]**. This is the one case where the
curve was checked and the curve agreed with the point: a tie everywhere, not a
tie at one spacing.

**A methodological trap worth recording.** The first run trained a fresh model
with `--tta geom` and appeared to gain 0.0122 standalone. The fold weights are
not bit-reproducible -- cuDNN's convolution backward picks nondeterministic
kernels, so the same seed and the same data give different weights -- and half
of that apparent gain was seed noise. Re-scoring the *shipped* weights under
both TTA modes isolated the real effect at 0.0061. Any inference-time change
must be measured by re-scoring saved weights, never by retraining.

**Why the standalone gain vanishes: the blend already averages.** This is
exactly item 3 again. Three seeds improved the slab standalone 0.2749 -> 0.2726
and left the blend at 0.2515 -> 0.2516; fourteen geometric views improve it
0.2730 -> 0.2669 and leave the blend at -0.0001. Both are within-stream variance
reduction, and a three-stream blend has already removed the variance that
averaging removes. Not shipped -- it would triple inference for nothing and add
a code path to the container.

### N6. Ship the fold models rather than the refit -- DONE, measured, a tie

It was listed as unmeasurable, and against our own out-of-fold predictions it
is: four of five fold models saw any given training scan. That is a fact about
*those* predictions, not about the idea, and the idea is testable one level up.
`scripts/nested_foldens.py` holds out a center, builds five folds inside what
remains, averages them on the held-out center, and compares against one model
fitted on all of what remains -- the shipped comparison exactly, with nothing
leaking. 42 trainings, ~30 minutes, slab only (0.60 of the blend against the
CNN's 0.15, and six times faster to train).

    center      n     refit   fold-ens        delta
      -1.0     89    0.2798     0.2842      +0.0044
      1.47     25    0.3711     0.3166      -0.0545
       2.3    207    0.2498     0.2314      -0.0184
       2.4    149    0.3391     0.3078      -0.0313
      2.46    528    0.2481     0.2480      -0.0001
       3.3     39    0.5114     0.4818      -0.0296
       3.9    325    0.3265     0.3346      +0.0081

    pooled refit     0.2889 / 0.9578
    pooled fold-ens  0.2830 / 0.9582
                    -0.0059  CI [-0.0162,+0.0044]  TIE

**Submitted 2026-08-17 and it LOST: board 0.2657 -> 0.2723, +0.0066.**

The nested measurement was real and the shipping decision was wrong, because
the measurement was of the wrong thing: `nested_foldens.py` compares refit
against fold-ensemble **for the slab alone**. This project's own rule, written
the same day, is that a change to one stream must be measured in the blend. The
honest per-center predictions were saved in nested_foldens.npz and could have
been blended; that step was skipped.

**The mechanism is the same one N4 failed on.** Averaging five fold models
shrinks the logits: std 4.505 -> 4.232, mean |z| 4.175 -> 3.924, about 6.1% less
spread. The blend's weights and clip were fitted against the refit model's
confidence scale, so a systematically less-confident stream arrives
miscalibrated. Label smoothing shrank logits and cost +0.0066 in the blend;
fold ensembling shrank logits and cost +0.0066 on the board. Same mechanism,
same magnitude, reached two different ways.

**If it were ever revisited it would need the blend weights and clip re-fitted
to the fold-ensemble stream** -- but that is weight selection, which is where
the +0.0058 selection bias lives, for a change whose own standalone gain is a
tie. Not worth it.

**Original reading, kept because the reasoning was sound and the scope was not:**

**A tie, but a different kind of tie from the others.** Five of seven centers
favour it, which is not significant on a sign test, and the interval is wide
because variance is dominated by seven center-sized blocks -- the measurement is
underpowered rather than null. What separates it from geometric TTA and label
smoothing is that **N6 chooses nothing from the data**, so it carries none of
the +0.0058 selection bias, and its complexity cost is five weight files rather
than a new code path with a fitted parameter.

Built as `submission_foldens.zip` for the board to settle: streams in
`main.py` now accept several weight files and average members in logit space
alongside the mirror, backwards compatible with single-file bundles. The
classical stream is unchanged, since no per-fold classical models were saved, so
this covers the 0.75 of blend weight that is CNN plus slab.

Original note, kept for the record:

Standard practice, never done here because it cannot be measured honestly with
our own out-of-fold predictions (four of five fold models saw any given training
scan). Averaging five models each trained on 80% usually beats one trained on
100%, and inference cost is irrelevant at our budget.

Would ship on prior rather than measurement, which is against the discipline
that has served this project -- so it is listed last, and only worth doing if
something independent corroborates it.

### Explicitly not worth trying, on this label set

- **Anything aimed at the last 4%.** Those scans are image-label mismatches.
  A model that gets them right is a model fitted to clinical error.

- **More streams of the same kind.** Five attempts, one rule, no exceptions.
- **Re-parameterizations.** Polar settled it: same information, same errors.
- **More tuning of epochs/depth/width.** Audited and at a local optimum.
- **Anything that only improves sigma=0 CV.** The gap is 70% population
  difference; internal gains that do not survive the stress test are noise.
