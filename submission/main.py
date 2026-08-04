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

    Returns None if the bundle has no model, which makes predict_one fall back
    to a constant rather than crashing. That keeps a weightless zip a valid
    (if useless) submission, which is what makes it usable as a harness test.
    """
    path = ASSETS_DIR / "model.joblib"
    if not path.exists():
        log.warning("No model at %s, running as a constant baseline.", path)
        return None

    import joblib

    bundle = joblib.load(path)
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
        return 0.5

    from dat.features import extract, load_rois
    from dat.resample import normalize, resample_volume

    resampled = resample_volume(nifti_path)
    volume = normalize(resampled.data)
    feats = extract(volume, load_rois())

    # Index by the stored column order, never by dict iteration order.
    row = np.array([[feats.get(c, 0.0) for c in model.feature_cols]], dtype=np.float64)
    row = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)
    # predict_proba on the bundle applies the calibrator and the clip, so the
    # probability returned here is the one that was validated. Do not unwrap
    # bundle.model and call it directly.
    return float(model.predict_proba(row)[0])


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
