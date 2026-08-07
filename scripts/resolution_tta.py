"""Does averaging predictions across simulated resolutions help on shifted data?

The reasoning. A test scan arrives at an effective resolution we do not know and
cannot measure directly. Scoring it once implicitly assumes that resolution
matches the training distribution, which the leaderboard says is wrong by about
sigma=1.1. Scoring it at several simulated resolutions and averaging replaces
that assumption with a hedge: the average is less sensitive to being wrong about
where the scan sits.

This is not the same as the blur augmentation already in training. That makes
the model robust; this makes the *prediction* robust, and the two compose --
an augmented model is exactly what makes the extra blurred views worth
averaging, because it scores them sensibly instead of falling apart.

Blur only ever adds. A scan already at sigma_true, blurred by a further
sigma_tta, sits at sqrt(sigma_true^2 + sigma_tta^2), so TTA cannot sharpen a
coarse scan back toward the training distribution -- it can only cover the
range above it. That asymmetry is the reason this might fail, and it is what
the table below actually tests.

Averaging happens in logit space, matching how the mirror TTA already in the
pipeline works, so a confident view is not diluted by an unconfident one the
way a probability average would.

Usage:
    python scripts/resolution_tta.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dat.cnn import load_weights, predict_logits  # noqa: E402
from dat.features import extract, load_rois  # noqa: E402
from dat.validation import grouped_folds, infer_center  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))

# What the test set might be shifted by, in voxels of the 2mm grid.
TRUE_SHIFTS = (0.0, 0.75, 1.5)
# What to average over at inference.
TTA_LEVELS = (0.0, 0.75, 1.5)
# The fine cache is 1.5mm, so a shift expressed in 2mm voxels is this many of
# its voxels. Without this the two streams would be blurred by different
# physical amounts.
FINE_SCALE = 2.0 / 1.5


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main() -> None:
    from sklearn.metrics import log_loss, roc_auc_score

    import calibrate as C

    rois = load_rois()
    coarse = np.load(DATA_DIR / "cache_train_reg.npy", mmap_mode="r")
    fine = np.load(DATA_DIR / "cache_train_hr_reg.npy", mmap_mode="r")
    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"]
    y = (
        pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
        .set_index("uid")["is_pathologic"]
        .reindex(uids)
        .to_numpy()
    )
    geometry = pd.read_csv(DATA_DIR / "geometry.csv").set_index("uid").reindex(uids).reset_index()
    centers = infer_center(geometry)
    folds = list(grouped_folds(pd.Series(y), centers))
    cols = [c for c in pd.read_csv(DATA_DIR / "features.csv").columns if c != "uid"]

    def classical_matrix(sigma: float) -> np.ndarray:
        rows = []
        for i in range(coarse.shape[0]):
            v = np.asarray(coarse[i], dtype=np.float32)
            if sigma > 0:
                v = ndimage.gaussian_filter(v, sigma)
            rows.append(extract(v, rois))
        m = pd.DataFrame(rows)[cols].to_numpy(dtype=np.float64)
        return np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)

    # Effective blur is the quadrature sum, so only the distinct totals need
    # computing rather than every (true, tta) pair.
    totals = sorted({float(np.hypot(t, a)) for t in TRUE_SHIFTS for a in TTA_LEVELS})
    print(f"Extracting classical features at {len(totals)} effective blur levels...")
    Xc = {}
    for s in totals:
        Xc[s] = classical_matrix(s)
        print(f"  sigma_eff={s:.2f} done", flush=True)

    # Train once, on unblurred data, exactly as the shipped model is.
    X0 = Xc[0.0]
    print("\nScoring...")
    cls_pred = {s: np.zeros(len(y)) for s in totals}
    cnn_pred = {s: np.zeros(len(y)) for s in totals}
    for k, (train_idx, val_idx) in enumerate(folds, start=1):
        members = []
        for name in ("lgbm", "logreg"):
            m = C.BASE_MODELS[name]()
            m.fit(X0[train_idx], y[train_idx])
            members.append(m)
        model = load_weights(DATA_DIR / f"cnnblur_fold{k}_seed0.pt", device="cuda")
        block = np.asarray(fine[val_idx], dtype=np.float32)
        for s in totals:
            cls_pred[s][val_idx] = np.mean(
                [m.predict_proba(Xc[s][val_idx])[:, 1] for m in members], axis=0
            )
            vv = (
                block
                if s == 0
                else np.stack([ndimage.gaussian_filter(x, s * FINE_SCALE) for x in block])
            )
            cnn_pred[s][val_idx] = 1.0 / (1.0 + np.exp(-predict_logits(model, vv, "cuda")))
        print(f"  fold {k} done", flush=True)

    def blend_at(true_sigma: float, tta: tuple[float, ...]) -> np.ndarray:
        """Blend, averaging over TTA levels in logit space."""
        views = []
        for a in tta:
            s = float(np.hypot(true_sigma, a))
            views.append(0.5 * logit(cls_pred[s]) + 0.5 * logit(cnn_pred[s]))
        z = np.mean(views, axis=0)
        return 1.0 / (1.0 + np.exp(-z))

    print(f"\n{'true sigma':>11} |{'no TTA':>10}{'TTA':>10}{'delta':>10}")
    print("-" * 42)
    for t in TRUE_SHIFTS:
        a = blend_at(t, (0.0,))
        b = blend_at(t, TTA_LEVELS)
        la = log_loss(y, np.clip(a, 1e-6, 1 - 1e-6), labels=[0, 1])
        lb = log_loss(y, np.clip(b, 1e-6, 1 - 1e-6), labels=[0, 1])
        print(f"{t:11.2f} |{la:10.4f}{lb:10.4f}{lb - la:+10.4f}")

    print(f"\n{'true sigma':>11} |{'no TTA':>10}{'TTA':>10}   (AUROC)")
    for t in TRUE_SHIFTS:
        a = roc_auc_score(y, blend_at(t, (0.0,)))
        b = roc_auc_score(y, blend_at(t, TTA_LEVELS))
        print(f"{t:11.2f} |{a:10.4f}{b:10.4f}{b - a:+10.4f}")

    # Paired bootstrap at the shift the leaderboard implies.
    a = np.clip(blend_at(0.75, (0.0,)), 1e-6, 1 - 1e-6)
    b = np.clip(blend_at(0.75, TTA_LEVELS), 1e-6, 1 - 1e-6)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), size=(4000, len(y)))

    def bl(p):
        return (-(y * np.log(p) + (1 - y) * np.log(1 - p)))[idx].mean(axis=1)

    d = bl(b) - bl(a)
    lo, hi = np.percentile(d, [2.5, 97.5])
    verdict = "better" if hi < 0 else ("worse" if lo > 0 else "TIE")
    print(f"\nTTA vs none at true sigma=0.75: {d.mean():+.4f}  95% CI [{lo:+.4f},{hi:+.4f}]  {verdict}")


if __name__ == "__main__":
    main()
