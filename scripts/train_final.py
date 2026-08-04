"""Fit the baseline on all training data and save it for inference.

Saves the fitted model together with the exact feature column order. That
ordering is not incidental bookkeeping: the model indexes features by position,
so if inference assembles them in a different order every prediction is
silently wrong while the code appears to run fine.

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

from dat.validation import grouped_folds, infer_center, report  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))
ASSETS = Path(__file__).resolve().parent.parent / "submission" / "assets"


def main() -> None:
    feats = pd.read_csv(DATA_DIR / "features.csv")
    labels = pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
    geometry = pd.read_csv(DATA_DIR / "geometry.csv")

    df = feats.merge(labels, on="uid").merge(geometry[["uid", "zoom_x"]], on="uid")
    df["center"] = infer_center(df)

    feature_cols = [c for c in feats.columns if c != "uid"]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    y = df["is_pathologic"].to_numpy()

    from lightgbm import LGBMClassifier

    def make() -> LGBMClassifier:
        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.8,
            verbose=-1,
        )

    # Re-derive the honest estimate here so the number recorded alongside the
    # shipped model is the one that was actually validated, not a remembered
    # figure from a previous run.
    oof = np.zeros(len(y))
    for train_idx, val_idx in grouped_folds(df["is_pathologic"], df["center"], n_splits=5):
        model = make()
        model.fit(X[train_idx], y[train_idx])
        oof[val_idx] = model.predict_proba(X[val_idx])[:, 1]
    scores = report(y, oof)
    print("Grouped CV: " + "  ".join(f"{k}={v:.4f}" for k, v in scores.items()))

    final = make()
    final.fit(X, y)

    ASSETS.mkdir(parents=True, exist_ok=True)
    out = ASSETS / "model.joblib"
    joblib.dump({"model": final, "feature_cols": feature_cols, "cv": scores}, out)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.2f} MB), {len(feature_cols)} features")


if __name__ == "__main__":
    main()
