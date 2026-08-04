"""Export the fitted model to the version-independent JSON format, and verify.

The verification is the point of the script. A serializer that silently drops a
scaler or transposes a coefficient vector produces a model that still runs and
still returns plausible probabilities, so the only way to know the export is
faithful is to score the same inputs both ways and compare.

Checks against the full training feature table rather than a handful of rows,
because a disagreement confined to the tails is exactly the kind that costs
the most under log loss and the least under a spot check.

Usage:
    python scripts/export_model.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dat import portable  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))
ASSETS = Path(__file__).resolve().parent.parent / "submission" / "assets"

# Tight enough to catch a real discrepancy, loose enough to tolerate float64
# reassociation: the blend mean and the dot product are not summed in the same
# order in both paths.
TOLERANCE = 1e-9


def main() -> None:
    src = ASSETS / "model.joblib"
    dst = ASSETS / "model.json"

    if not src.exists():
        raise SystemExit(f"No fitted model at {src}. Run scripts/train_final.py first.")

    bundle = joblib.load(src)
    portable.export(bundle, dst)
    print(f"Exported {dst} ({dst.stat().st_size / 1e6:.2f} MB)")

    loaded = portable.load(dst)

    if list(loaded.feature_cols) != list(bundle.feature_cols):
        raise SystemExit("Feature column order differs between pickle and export.")
    if abs(loaded.clip - bundle.clip) > 0:
        raise SystemExit(f"Clip differs: {loaded.clip} vs {bundle.clip}")

    feats = pd.read_csv(DATA_DIR / "features.csv")
    X = (
        feats[bundle.feature_cols]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )

    raw_a, raw_b = bundle.raw_proba(X), loaded.raw_proba(X)
    fin_a, fin_b = bundle.predict_proba(X), loaded.predict_proba(X)

    raw_diff = float(np.abs(raw_a - raw_b).max())
    fin_diff = float(np.abs(fin_a - fin_b).max())
    print(f"Checked {len(X)} rows")
    print(f"  max |raw difference|:   {raw_diff:.3e}")
    print(f"  max |final difference|: {fin_diff:.3e}")

    if max(raw_diff, fin_diff) > TOLERANCE:
        raise SystemExit(f"Export does NOT match the pickle (tolerance {TOLERANCE:g}).")
    print("Export matches the pickle.")


if __name__ == "__main__":
    main()
