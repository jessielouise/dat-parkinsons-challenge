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

## Open questions

These are marked `ASSUMED` or `TODO` in the code and need confirming against
the official competition pages, which require registration to read:

- Exact runtime mount paths and submission format column names.
- The official evaluation metric. `validation.report` tracks AUC, average
  precision, log loss, and Brier until this is pinned down. Whether the metric
  is rank-based or calibration-sensitive changes the modeling.
- Runtime time and memory budget.
- Whether released volumes are already spatially normalized to a template,
  which determines how region definitions in `features.py` get built.

## Setup

```bash
python -m venv .venv && .venv/Scripts/activate && pip install -r requirements.txt
```
