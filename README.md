# DaT Parkinson's Challenge

Entry for the [DrivenData DaT Parkinson's Challenge](https://www.drivendata.org/competitions/311/dat-parkinsons-challenge/).

Classify dopamine transporter (DaT) SPECT brain scans as normal or abnormal.
Data comes from ten hospital centers in France, annotated by nuclear medicine
experts. Deadline: **Sept 16, 2026**.

## Data handling

**No scan data ever enters this repository.** The data agreement requires
deleting all local copies once the competition ends, and these are patient
images. `.gitignore` blocks `data/` and every NIfTI and DICOM extension. If you
find yourself running `git add -f` on anything under `data/`, stop.

## Submission model

This is a **code execution** competition. You do not upload predictions, you
upload a zip of inference code that DrivenData runs in a container against
held-out scans. Consequences that shape the whole project:

- No network access at inference. Trained weights ship inside the zip.
- No retraining at inference time.
- Each test sample must be scored independently. Using test-set-wide statistics
  as features is against the rules.
- Volumes are read from direct paths built from submission-format uids, not by
  globbing.

Build the bundle with:

```bash
python scripts/build_submission.py
```

## Layout

```
submission/main.py        Runtime entrypoint. Reads submission_format.csv,
                          scores each uid, writes submission.csv.
submission/assets/        Trained weights, bundled into the zip. Gitignored.
src/dat/features.py       Striatal feature extraction (the classical baseline).
src/dat/validation.py     Center-grouped cross-validation and scoring.
scripts/build_submission.py  Packages submission.zip reproducibly.
notebooks/                EDA.
data/                     Competition data. Gitignored, never committed.
```

`submission/main.py` and the training code both import from `src/dat`, so
feature extraction cannot silently differ between train and inference. That
mismatch is the most common way a code-execution submission scores far below
its local CV.

## Approach

A local GPU is available (no local disk space, so data and the venv live on an
external drive, see below), which puts a 3D CNN on the table as a first-class
option rather than a stretch goal. Still worth building the classical pipeline
first: it's fast, interpretable, and a meaningful baseline to beat. DaT scans
have a well-understood clinical signal, striatal binding ratios in the caudate
and putamen relative to a background region. A normal scan shows two symmetric
comma shapes, an abnormal one a shrunken blob with the putamen hit hardest.

1. Extract specific binding ratios per region per hemisphere, plus
   putamen-to-caudate ratios and left/right asymmetry indices.
2. Fit logistic regression and LightGBM on those features. This is the number
   to beat.
3. Validate with **center-grouped** folds, never random k-fold. See the
   docstring in `src/dat/validation.py` for why this matters more here than in
   most competitions.
4. Train a small 3D CNN (or 2.5D slice ensemble) on the GPU, using `torchio`
   for volume loading, patch sampling, and augmentation. Compare honestly
   against the baseline under the same grouped CV before trusting it.

## Working off an external drive

No local disk space, so `data/`, the `.venv`, and trained weights should all
live on the external drive rather than the main disk.

- Set `DAT_DATA_DIR` to the drive path before running any script; `main.py`
  and training code read it (falling back to `/code_execution/data`, the fixed
  in-container path, when unset). Use an env var rather than a hardcoded path
  since drive letters aren't stable across reboots or machines.
- Create the venv on the drive too:
  `python -m venv /path/on/drive/.venv`, or symlink `.venv` there.
- `DAT_OUTPUT_PATH` similarly overrides where `main.py` writes its output CSV
  for local dry runs, since `/code_execution/submission/` won't exist outside
  the container.

## Confirmed from the data

Data lives on the external drive at `D:\DaT parkinsons Challenge`:
`niftis_utCGpHE.zip` (1362 training scans, 660MB), `train_labels_JNDlMjr.csv`,
and `smoke_test_data_2gePzfM.tar.gz`, which is the official code-execution
runtime example containing `niftis/`, `submission_format.csv`, and
`test_labels.csv`.

- Columns are `uid` and `is_pathologic` (float 0.0/1.0 in training labels; the
  submission format ships the same column filled with placeholder 0.5).
- The runtime layout `data/niftis/{uid}.nii.gz` plus
  `data/submission_format.csv` is confirmed by the smoke test bundle.
- **Volumes are not on a common grid.** Shape, voxel spacing, and slice count
  all vary per scan: a six-file sample ranged from 128x128x45 at 1.5mm to
  256^3 at 2.46mm. Orientation is consistently RAS, so no flips or transposes
  are needed, only resampling. Registration or resampling to a common space is
  therefore a required first step for both the classical features and any CNN,
  not an optional refinement.

## Metric: log loss

Confirmed from the problem description. **Log loss ranks the leaderboard;
AUROC is displayed for reference only and does not affect standings or
prizes.** This shapes the modeling more than anything else about the task:

- Log loss is unbounded on confident mistakes. Predicting 0.999 on a scan that
  is actually normal costs 6.9, while a confident correct call earns almost
  nothing. The score is dominated by the worst few predictions.
- The labels are expert reads, and the organizers state that roughly one in
  five DaT examinations is genuinely difficult to interpret. Some fraction of
  the labels is therefore irreducibly ambiguous, and near-certain predictions
  claim a confidence about the *annotator* the data cannot support. Hence the
  clip bound in `dat.calibration`, which is tuned rather than guessed.
- Ensembling helps more than it would under AUC: log loss is convex, so by
  Jensen's inequality the loss of an average prediction never exceeds the
  average of the losses.

Current standing, nested grouped CV (`scripts/calibrate.py`):

| pipeline | log loss | AUROC |
|---|---|---|
| constant base rate (0.548) | 0.688 | 0.500 |
| LightGBM, raw | 0.520 | 0.878 |
| LightGBM + Platt + clip | 0.442 | 0.877 |
| blend + clip | 0.427 | 0.884 |
| **+ template registration (shipped)** | **0.380** | 0.909 |
| + mirror TTA (shipped, but a tie) | 0.376 | 0.911 |

Mirror augmentation was tried in four forms — averaging the two views'
features, averaging their predictions, stacking mirrored rows into training,
and prediction-averaging on top of that. **All four are statistical ties**
(paired bootstrap CIs all straddle zero). The reason is measurable: the two
views correlate at a median of 0.995 across features, so the pipeline is
already close to symmetric and there is almost no independent noise for
averaging to cancel.

Prediction-averaging ships anyway — it has the best point estimate on all
three metrics, averaging is weakly beneficial under a convex loss, and it costs
0.3 s/scan against a 3-hour budget. But it is **not** a demonstrated gain, and
it should be the first thing dropped if it ever complicates something.

One real finding did fall out: `putamen_caudate_left` correlates only **0.217**
between the two views, against >0.93 for every other feature. It is a ratio
whose denominator can approach zero, and it is mostly noise. Worth either
stabilizing the denominator or dropping it.

Isotonic calibration measured worse than both alternatives; it overfits
exactly the tails that decide log loss. Platt on the blend was a statistical
tie with plain clipping (paired bootstrap CI straddled zero), so the pipeline
with fewer fitted parameters ships.

## Pipeline order

Each stage consumes the previous one's output, and the ROI masks must be built
in the same space the features are later measured in:

```bash
python scripts/scan_geometry.py            # -> geometry.csv
python scripts/preprocess.py               # -> cache_train.npy   (anchor only)
python scripts/build_registered_cache.py   # -> cache_train_reg.npy + template
python scripts/build_rois.py --cache cache_train_reg.npy
python scripts/baseline.py                 # -> features.csv
python scripts/calibrate.py                # picks the calibration arm
python scripts/train_final.py              # -> assets/model.joblib
python scripts/build_submission.py         # -> submission.zip
```

## Runtime (confirmed)

From the code submission format page:

```
/code_execution/            <- working directory
├── data/                   <- read-only
│   ├── niftis/{uid}.nii.gz
│   └── submission_format.csv
├── src/                    <- the zip unpacks HERE
└── submission.csv          <- predictions go HERE
```

**The code lands in `src/` but the output belongs at the working-directory
root.** Writing it next to the code gives a run that looks healthy in the logs
and scores nothing.

- **Python 3.12 only.** Dependencies are fixed by the runtime repo's
  `pyproject.toml` / `uv.lock`; extra packages must be requested in advance
  since there is no network access.
- 3 hours for the full test set, 6 minutes for a smoke test. Current cost is
  ~0.28 s/scan single-threaded, so the classical pipeline has enormous headroom.
- One A100 (80GB), 24 vCPUs, 220GB RAM. The CNN path is viable at inference,
  not just in training.
- **Nothing about the test set may be logged** — no uids, no per-scan values.
  The rules treat that as evidence samples were not scored independently, and
  it is grounds for disqualification.

## Open questions

- Whether the pickled model loads cleanly under the runtime's exact library
  versions. Local dev is Python 3.13 / scikit-learn 1.9 / LightGBM 4.7, and the
  container is Python 3.12 with whatever the runtime repo pins. Unpickling
  estimators across scikit-learn versions is a known failure mode. Check the
  runtime repo's lockfile and match it locally before trusting a submission.

## Setup

```bash
python -m venv .venv && .venv/Scripts/activate && pip install -r requirements.txt
```

Point the code at the data on the external drive (PowerShell):

```powershell
$env:DAT_DATA_DIR = "D:\DaT parkinsons Challenge\smoke_test"
$env:DAT_OUTPUT_PATH = "$env:TEMP\submission.csv"
python submission\main.py
```

Running `main.py` against the extracted smoke test is the fastest way to check
the harness end to end before touching the model.
