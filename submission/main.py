"""Inference entrypoint for the DrivenData code-execution runtime.

The runtime mounts test data read-only and runs this script with no network
access. Confirmed against the official smoke-test bundle
(smoke_test_data_2gePzfM.tar.gz): volumes live at

    /code_execution/data/niftis/{uid}.nii.gz

and the file to fill in is submission_format.csv, columns `uid`,
`is_pathologic` (placeholder value 0.5 per row). `uid` comes from that file;
use direct paths built from it rather than globbing the data directory.

Runtime, confirmed from the code submission format page:

    /code_execution/                <- working directory
    |-- data/                       <- read-only
    |   |-- niftis/{uid}.nii.gz
    |   `-- submission_format.csv
    |-- src/                        <- this zip is unpacked HERE, not at root
    `-- submission.csv              <- write predictions HERE

Note the two are not the same directory: the code lands in src/ but the output
belongs at the working-directory root, one level up. Writing it beside the code
produces a run that looks perfectly healthy in the logs and scores nothing.

Budget: 3 hours for the full test set, 6 minutes for a smoke test, on 24 vCPUs
with 220GB RAM and one A100. Python 3.12 only, no network, no root.

Nothing about the test set may be logged -- not uids, not per-scan values, not
counts of anything conditioned on the data. The rules treat that as evidence
that samples were not processed independently, and it is grounds for
disqualification. Progress logging is fine; logging is capped at 300 lines of
300 characters anyway.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# In the submission zip the dat package sits beside this file; in the repo it
# lives under src/. Make both work so the same script is testable locally and
# runnable in the container.
_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent / "src"):
    if (_candidate / "dat").is_dir():
        sys.path.insert(0, str(_candidate))
        break

# Confirmed runtime layout (see smoke test bundle). The code-execution
# container always mounts data at /code_execution/data, so DAT_DATA_DIR is only
# for local dry runs against data living on an external drive (no space for it
# on the main disk).
ROOT = Path("/code_execution")
DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", ROOT / "data"))
NIFTI_DIR = DATA_DIR / "niftis"
SUBMISSION_FORMAT = DATA_DIR / "submission_format.csv"
# Root of the working directory, NOT ROOT / "submission" / -- the spec puts
# submission.csv at /code_execution/submission.csv while the code unpacks into
# /code_execution/src/.
OUTPUT_PATH = Path(os.environ.get("DAT_OUTPUT_PATH", ROOT / "submission.csv"))

# Model weights are baked into the submission zip alongside this file.
ASSETS_DIR = Path(__file__).parent / "assets"

# Confirmed column names from submission_format.csv / train_labels.csv.
UID_COL = "uid"
PRED_COL = "is_pathologic"

# Prediction for a scan that could not be processed. The training base rate
# (54.8% pathologic) rather than 0.5: under log loss the prior is the optimal
# constant guess, and it is a property of the training set, so using it does
# not depend on anything about the test set.
FALLBACK_PROB = 0.548

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("dat")


def load_model():
    """Load trained artifacts from ASSETS_DIR.

    Returns None if the bundle has no model, which makes predict_one fall back
    to a constant rather than crashing. That keeps a weightless zip a valid
    (if useless) submission, which is what makes it usable as a harness test.
    """
    path = ASSETS_DIR / "model.json"
    if not path.exists():
        log.warning("No model at %s, running as a constant baseline.", path)
        return None

    # JSON, not joblib. A pickle encodes the internal layout of scikit-learn
    # and LightGBM classes, which is not a stable interface across versions --
    # and the model is fitted locally on Python 3.13 while this runs on 3.12
    # with the runtime's own pins. The JSON form stores a LightGBM text booster
    # plus plain arrays, so it cannot be broken by a dependency bump.
    from dat.portable import load

    bundle = load(path)
    log.info(
        "Loaded model with %d features, clip=%g, grouped CV log_loss=%.4f auc=%.4f",
        len(bundle.feature_cols),
        bundle.clip,
        bundle.cv.get("log_loss", float("nan")),
        bundle.cv.get("auc", float("nan")),
    )
    return bundle


def predict_one(model, nifti_path: Path) -> float:
    """Return P(pathologic) for a single scan.

    Each test sample is processed independently, as the rules require: the
    resampling anchor, intensity normalization, and every feature are computed
    from this volume alone, with no reference to other test samples.
    """
    if model is None:
        return FALLBACK_PROB

    from dat.features import extract, load_rois
    from dat.mirror import mirrored_features
    from dat.register import load_template, register_to_template
    from dat.resample import normalize, resample_volume

    # Three stages, and all three must match how the training features were
    # built or the model is reading different quantities than it was fit on:
    #   1. resample onto the common grid, anchored on the bright-voxel centroid
    #   2. align that onto the shipped template by cross-correlation
    #   3. score ROIs that were themselves defined in the aligned space
    rois = load_rois()
    template = load_template()

    resampled = resample_volume(nifti_path)
    volume = normalize(resampled.data)
    volume, _ = register_to_template(volume, template)

    # Two views: the volume as-is, and its left-right mirror scored through the
    # same (slightly asymmetric) masks and mapped back into the original frame.
    views = [extract(volume, rois), mirrored_features(volume, rois, template)]

    # Index by the stored column order, never by dict iteration order.
    rows = np.array(
        [[f.get(c, 0.0) for c in model.feature_cols] for f in views], dtype=np.float64
    )
    rows = np.nan_to_num(rows, nan=0.0, posinf=0.0, neginf=0.0)

    # Average the raw scores, then calibrate once. Averaging after calibration
    # would be a different (and unvalidated) operation, since the clip is
    # non-linear.
    return float(model.calibrate(model.raw_proba(rows).mean(keepdims=True))[0])


def main() -> None:
    log.info("Reading submission format from %s", SUBMISSION_FORMAT)
    submission = pd.read_csv(SUBMISSION_FORMAT)
    log.info("Got %d rows to predict.", len(submission))

    model = load_model()

    preds: list[float] = []
    n_failed = 0
    for i, uid in enumerate(submission[UID_COL], start=1):
        path = NIFTI_DIR / f"{uid}.nii.gz"
        try:
            preds.append(float(predict_one(model, path)))
        except Exception:
            # A single bad scan must never take down the whole run. Fall back
            # to the base rate and keep going.
            #
            # Deliberately NOT logging the uid or the traceback: both leak
            # information about individual test examinations, which the rules
            # treat as evidence that samples were not scored independently.
            # The count alone is enough to notice something went wrong, and it
            # is reported once at the end rather than per scan.
            n_failed += 1
            preds.append(FALLBACK_PROB)
        if i % 50 == 0:
            log.info("  %d/%d done", i, len(submission))

    if n_failed:
        log.warning("%d scan(s) fell back to the prior.", n_failed)

    submission[PRED_COL] = np.clip(preds, 1e-6, 1 - 1e-6)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(OUTPUT_PATH, index=False)
    log.info("Wrote %d predictions to %s", len(submission), OUTPUT_PATH)


if __name__ == "__main__":
    main()
