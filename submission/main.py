"""Inference entrypoint for the DrivenData code-execution runtime.

The runtime mounts test data read-only and runs this script with no network
access. Confirmed against the official smoke-test bundle
(smoke_test_data_2gePzfM.tar.gz): volumes live at

    /code_execution/data/niftis/{uid}.nii.gz

and the file to fill in is submission_format.csv, columns `uid`,
`is_pathologic` (placeholder value 0.5 per row). `uid` comes from that file;
use direct paths built from it rather than globbing the data directory.

STILL ASSUMED, not yet confirmed:
  - the runtime time and memory budget
  - whether GPU is available in the execution container (train-time GPU use is
    fine regardless, since inference just loads baked-in weights)

Get this script running end to end against their harness with the dummy model
BEFORE investing in modeling.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Confirmed runtime layout (see smoke test bundle). The code-execution
# container always mounts data at /code_execution/data, so DAT_DATA_DIR is only
# for local dry runs against data living on an external drive (no space for it
# on the main disk).
ROOT = Path("/code_execution")
DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", ROOT / "data"))
NIFTI_DIR = DATA_DIR / "niftis"
SUBMISSION_FORMAT = DATA_DIR / "submission_format.csv"
OUTPUT_PATH = Path(
    os.environ.get("DAT_OUTPUT_PATH", ROOT / "submission" / "submission.csv")
)

# Model weights are baked into the submission zip alongside this file.
ASSETS_DIR = Path(__file__).parent / "assets"

# Confirmed column names from submission_format.csv / train_labels.csv.
UID_COL = "uid"
PRED_COL = "is_pathologic"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("dat")


def load_model():
    """Load trained artifacts from ASSETS_DIR.

    Returns None while this is still a stub, which makes predict_one fall back
    to a constant. Replace with real deserialization once training exists.
    """
    if not ASSETS_DIR.exists():
        log.warning("No assets directory at %s, running as a constant baseline.", ASSETS_DIR)
        return None
    # e.g. return joblib.load(ASSETS_DIR / "model.joblib")
    return None


def predict_one(model, nifti_path: Path) -> float:
    """Return P(abnormal) for a single scan.

    Each test sample must be processed independently. Do not use statistics
    computed across the test set, the competition rules forbid it.
    """
    if model is None:
        return 0.5

    # Real pipeline will go here, mirroring src/dat/features.py exactly so that
    # train-time and inference-time feature extraction cannot drift apart.
    raise NotImplementedError("Wire up feature extraction and model scoring.")


def main() -> None:
    log.info("Reading submission format from %s", SUBMISSION_FORMAT)
    submission = pd.read_csv(SUBMISSION_FORMAT)
    log.info("Got %d rows to predict.", len(submission))

    model = load_model()

    preds: list[float] = []
    for i, uid in enumerate(submission[UID_COL], start=1):
        path = NIFTI_DIR / f"{uid}.nii.gz"
        try:
            preds.append(float(predict_one(model, path)))
        except Exception:
            # A single bad scan must never take down the whole run. Fall back to
            # the base rate and keep going.
            log.exception("Prediction failed for %s, falling back to 0.5", uid)
            preds.append(0.5)
        if i % 50 == 0:
            log.info("  %d/%d done", i, len(submission))

    submission[PRED_COL] = np.clip(preds, 1e-6, 1 - 1e-6)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(OUTPUT_PATH, index=False)
    log.info("Wrote %d predictions to %s", len(submission), OUTPUT_PATH)


if __name__ == "__main__":
    main()
