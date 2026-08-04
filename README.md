# DaT Parkinson's Challenge

Entry for the [DrivenData DaT Parkinson's Challenge](https://www.drivendata.org/competitions/311/dat-parkinsons-challenge/):
classify dopamine transporter SPECT brain scans as normal or abnormal. Deadline
Sept 16, 2026.

## Data

No scan data goes in this repo. These are patient images and the data agreement
requires deleting local copies after the competition. `.gitignore` covers
`data/` and the NIfTI/DICOM extensions.

Data lives on an external drive (no local disk space), along with the venv and
trained weights. Set `DAT_DATA_DIR` to point at it; unset, the code falls back
to `/code_execution/data`, the in-container path. `DAT_OUTPUT_PATH` overrides
where `main.py` writes for local dry runs.

Some notes from looking at the data:

- Labels are `uid` / `is_pathologic`. The submission format ships the same
  column filled with 0.5.
- Runtime layout is `data/niftis/{uid}.nii.gz` plus `data/submission_format.csv`.
- Volumes are not on a common grid — shape and voxel spacing vary per scan.
  Orientation is consistently RAS, so resampling is enough, no flips. This makes
  registration a required first step rather than an optional refinement.

## Submission model

This is a code execution competition: you upload inference code, not
predictions, and DrivenData runs it in a container. That means no network access
and no retraining at inference, weights ship in the zip, and each test sample
has to be scored independently (test-set-wide statistics as features are against
the rules). Volumes are read from paths built from submission-format uids rather
than by globbing.

The runtime unpacks the zip into `/code_execution/src/`, but `submission.csv`
belongs at `/code_execution/`. Writing it beside the code produces a run that
looks fine in the logs and scores nothing.

Other runtime constraints: Python 3.12, dependencies fixed by the runtime repo's
lockfile, 3 hours for the full test set, one A100 with 24 vCPUs. Nothing about
the test set may be logged, including uids — that's treated as evidence samples
weren't scored independently.

Build the bundle with:

```bash
python scripts/build_submission.py
```

## Layout

```
submission/main.py           Runtime entrypoint.
submission/assets/           Trained weights. Gitignored.
src/dat/features.py          Striatal feature extraction.
src/dat/validation.py        Center-grouped CV and scoring.
scripts/build_submission.py  Packages submission.zip.
notebooks/                   EDA.
data/                        Gitignored, never committed.
```

`main.py` and the training code both import from `src/dat`, so feature
extraction can't silently differ between train and inference.

## Approach

DaT scans have a well-understood clinical signal: striatal binding ratios in the
caudate and putamen relative to a background region. A normal scan shows two
symmetric comma shapes, an abnormal one a shrunken blob with the putamen hit
hardest. So the classical pipeline comes first — fast, interpretable, and a
baseline worth beating.

1. Extract binding ratios per region per hemisphere, plus putamen-to-caudate
   ratios and left/right asymmetry indices.
2. Fit logistic regression and LightGBM on those features.
3. Validate with center-grouped folds, not random k-fold. `src/dat/validation.py`
   has the reasoning.
4. A GPU is available, so a 3D CNN (or 2.5D slice ensemble) is on the table.
   Compare it against the baseline under the same grouped CV.

Stage order, since each step consumes the previous one's output and the ROI
masks have to be built in the space the features are measured in:

```bash
python scripts/scan_geometry.py            # -> geometry.csv
python scripts/preprocess.py               # -> cache_train.npy
python scripts/build_registered_cache.py   # -> cache_train_reg.npy + template
python scripts/build_rois.py --cache cache_train_reg.npy
python scripts/baseline.py                 # -> features.csv
python scripts/calibrate.py                # picks the calibration arm
python scripts/train_final.py              # -> assets/model.joblib
python scripts/build_submission.py         # -> submission.zip
```

## Metric

Log loss ranks the leaderboard; AUROC is shown for reference but doesn't affect
standings. That shapes the modeling more than anything else here. Log loss is
unbounded on confident mistakes, so the score is dominated by the worst few
predictions. And the labels are expert reads — the organizers say roughly one in
five DaT exams is genuinely hard to interpret — so near-certain predictions
claim a confidence about the annotator the data can't support. Hence the clip
bound in `dat.calibration`, which is tuned rather than guessed. Ensembling also
helps more than it would under AUC, since log loss is convex.

Current standing, nested grouped CV (`scripts/calibrate.py`):

| pipeline | log loss | AUROC |
|---|---|---|
| constant base rate | 0.688 | 0.500 |
| LightGBM, raw | 0.520 | 0.878 |
| LightGBM + Platt + clip | 0.442 | 0.877 |
| blend + clip | 0.427 | 0.884 |
| + template registration | 0.380 | 0.909 |
| + mirror TTA | 0.376 | 0.911 |

Notes on what didn't work:

- Mirror augmentation was tried four ways and all four are statistical ties
  (paired bootstrap CIs straddle zero). The two views correlate at a median of
  0.995 across features, so there's almost no independent noise to cancel.
  Prediction-averaging ships anyway on point estimates and cost, but it's not a
  demonstrated gain and should be the first thing dropped.
- That did surface a real defect: `putamen_caudate_left` correlated only 0.217
  between views, against >0.93 for everything else, and ranged over
  [-22.5, +80.5]. It was a ratio of SBRs, and SBR is background-subtracted, so
  on a severely degenerated scan the denominator approaches zero — 14 training
  scans have caudate uptake *below* the reference region, flipping its sign.
  Replaced with a bounded normalized difference `(p - c) / (|p| + |c|)`, which
  correlates 0.988 between views and keeps the signal (univariate AUC 0.563 vs
  0.571). A raw-mean ratio was also stable but lost most of the signal
  (AUC 0.516) by not subtracting background.

  Worth knowing what this did and didn't buy: single models improved clearly
  (LightGBM alone 0.469 → 0.434, +Platt 0.442 → 0.408), but the shipped blend
  was unchanged at 0.380. The logistic half was being hurt by the outliers and
  the blend was already absorbing it. The fix is still right — a feature that
  disagrees with itself by 80x is a liability on unseen centers regardless of
  what CV says today — but it is a robustness fix, not a scoring gain.
- Isotonic calibration measured worse than both alternatives; it overfits the
  tails that decide log loss. Platt on the blend tied with plain clipping, so
  the version with fewer fitted parameters ships.

## Model serialization

The submission ships `assets/model.json`, not a pickle. A pickle encodes the
internal layout of scikit-learn and LightGBM classes, which isn't a stable
interface — and the model is fitted locally on Python 3.13 while the container
runs 3.12 with the runtime's own pins. A submission that can't unpickle its own
model scores nothing, and it's the one failure you can't see locally.

Nothing here needs pickle: LightGBM has a stable text format, and a scaler plus
logistic regression is arithmetic. `dat/portable.py` writes both as JSON and
does the arithmetic in numpy. `scripts/export_model.py` re-verifies the export
against the pickle over all 1362 training rows on every run — currently exact
to 0.0.

This removes the unpickling failure mode, not every version risk: scikit-learn
is still imported (LightGBM does that itself), and LightGBM still parses its own
booster text. Matching the runtime lockfile locally is still worth doing.

## Open questions

- Nothing blocking. Next up is the 3D CNN on the registered cache.

## Setup

```bash
python -m venv .venv && .venv/Scripts/activate && pip install -r requirements.txt
```

Then point it at the data (PowerShell):

```powershell
$env:DAT_DATA_DIR = "D:\DaT parkinsons Challenge\smoke_test"
$env:DAT_OUTPUT_PATH = "$env:TEMP\submission.csv"
python submission\main.py
```

Running `main.py` against the extracted smoke test is the fastest way to check
the harness end to end.
