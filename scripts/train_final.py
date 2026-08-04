"""Fit the final model on all training data and save it for inference.

The shipped pipeline is a LightGBM + logistic-regression probability blend
followed by a clip, with the clip bound chosen on grouped out-of-fold
predictions. That combination was selected under nested grouped CV by
scripts/calibrate.py, which is the script to rerun if the features change --
the winning arm is an empirical result about this feature set, not a permanent
truth.

Why no parametric calibrator on top: Platt scaling on the blend measured as a
statistical tie (paired bootstrap CI on the log-loss difference straddled
zero), and isotonic was clearly worse because it overfits precisely the tails
where log loss is decided. Given a tie, the pipeline with fewer fitted
parameters is the one more likely to hold up on unseen centers.

Two things are saved alongside the model and must stay with it:

  - the exact feature column order, because the model indexes features by
    position, so a reordering at inference is silently wrong rather than
    loudly broken;
  - the clip bound, because the validated score is the clipped score.

Usage:
    python scripts/train_final.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dat.calibration import BlendModel, fit_calibrated  # noqa: E402
from dat.validation import infer_center  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))
ASSETS = Path(__file__).resolve().parent.parent / "submission" / "assets"


def make_model() -> BlendModel:
    """A fresh, unfitted copy of the blend.

    Must be a factory rather than a single instance: fit_calibrated builds one
    per fold and then one more on the full data, and reusing a fitted estimator
    across folds would leak.
    """
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return BlendModel(
        models=[
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=30,
                subsample=0.8,
                colsample_bytree=0.8,
                verbose=-1,
            ),
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        ]
    )


def main() -> None:
    feats = pd.read_csv(DATA_DIR / "features.csv")
    labels = pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
    geometry = pd.read_csv(DATA_DIR / "geometry.csv")

    df = feats.merge(labels, on="uid").merge(geometry[["uid", "zoom_x"]], on="uid")
    df["center"] = infer_center(df)

    feature_cols = [c for c in feats.columns if c != "uid"]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    y = df["is_pathologic"].to_numpy()

    print(f"{len(y)} scans, {len(feature_cols)} features, {y.mean():.1%} positive")

    bundle = fit_calibrated(
        make_model,
        X,
        y,
        groups=df["center"],
        feature_cols=feature_cols,
        method="none",
    )

    print(f"Clip bound: {bundle.clip:g}")
    print("Grouped CV: " + "  ".join(f"{k}={v:.4f}" for k, v in bundle.cv.items()))
    print(
        "  (the clip was picked on these same out-of-fold scores, so this log\n"
        "   loss is marginally optimistic. scripts/calibrate.py holds the\n"
        "   nested estimate, which is the one to quote.)"
    )

    ASSETS.mkdir(parents=True, exist_ok=True)
    out = ASSETS / "model.joblib"
    joblib.dump(bundle, out)
    print(f"\nWrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
