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

## Open questions

- The official evaluation metric. `validation.report` tracks AUC, average
  precision, log loss, and Brier until this is pinned down. Whether the metric
  is rank-based or calibration-sensitive changes the modeling.
- Runtime time and memory budget, and whether the execution container has a
  GPU. Only matters for inference cost, since training happens locally and
  weights ship inside the zip.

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
