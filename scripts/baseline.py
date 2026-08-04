"""Extract classical features and score the baseline under grouped CV.

Reports both grouped and random cross-validation on purpose. The gap between
them measures how much the model is leaning on center-specific signal rather
than anatomy, which is the failure mode most likely to separate a good local
score from a bad private leaderboard score.

Usage:
    python scripts/baseline.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dat.features import extract, load_rois  # noqa: E402
from dat.validation import (  # noqa: E402
    grouped_folds,
    infer_center,
    leave_one_center_out,
    report,
)

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))


def build_feature_table() -> pd.DataFrame:
    # The REGISTERED cache, matching what inference does: resample, align to
    # the template, then measure. Features built from the unregistered cache
    # would be a different quantity than main.py computes, and the mismatch is
    # silent -- both produce plausible numbers.
    X = np.load(DATA_DIR / "cache_train_reg.npy", mmap_mode="r")
    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"]
    rois = load_rois()

    rows = []
    for i in range(X.shape[0]):
        rows.append(extract(np.asarray(X[i]), rois))
        if (i + 1) % 300 == 0:
            print(f"  {i + 1}/{X.shape[0]}")

    feats = pd.DataFrame(rows)
    feats.insert(0, "uid", uids.values)
    return feats


def main() -> None:
    cache = DATA_DIR / "features.csv"
    if cache.exists():
        feats = pd.read_csv(cache)
        print(f"Loaded cached features {feats.shape}")
    else:
        print("Extracting features...")
        feats = build_feature_table()
        feats.to_csv(cache, index=False)
        print(f"Wrote {cache} {feats.shape}")

    labels = pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
    geometry = pd.read_csv(DATA_DIR / "geometry.csv")
    df = feats.merge(labels, on="uid").merge(geometry[["uid", "zoom_x"]], on="uid")
    df["center"] = infer_center(df)

    feature_cols = [c for c in feats.columns if c != "uid"]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    y = df["is_pathologic"].to_numpy()
    groups = df["center"]

    print(f"\n{len(y)} scans, {len(feature_cols)} features, {y.mean():.1%} positive")

    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models = {
        "logistic": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)
        ),
        "lightgbm": lambda: LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.8,
            verbose=-1,
        ),
    }

    for name, make in models.items():
        print(f"\n=== {name} ===")

        for split_name, folds in (
            ("grouped (by center)", list(grouped_folds(df["is_pathologic"], groups, n_splits=5))),
            ("random (leaky)", list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))),
        ):
            oof = np.zeros(len(y))
            for train_idx, val_idx in folds:
                model = make()
                model.fit(X[train_idx], y[train_idx])
                oof[val_idx] = model.predict_proba(X[val_idx])[:, 1]
            scores = report(y, oof)
            print(f"  {split_name:22s} " + "  ".join(f"{k}={v:.4f}" for k, v in scores.items()))

        print("  leave-one-center-out:")
        for center, train_idx, val_idx in leave_one_center_out(df["is_pathologic"], groups):
            if len(np.unique(y[val_idx])) < 2:
                continue
            model = make()
            model.fit(X[train_idx], y[train_idx])
            pred = model.predict_proba(X[val_idx])[:, 1]
            from sklearn.metrics import roc_auc_score

            print(f"    center {center:>5s}  n={len(val_idx):4d}  auc={roc_auc_score(y[val_idx], pred):.4f}")

    # Which features carry the signal, fit on everything for inspection only.
    model = models["lightgbm"]()
    model.fit(X, y)
    imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nTop features:")
    print(imp.head(12).to_string())


if __name__ == "__main__":
    main()
