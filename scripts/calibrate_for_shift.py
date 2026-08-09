"""Choose blend weights and the clip bound where the test set actually sits.

Every hyperparameter in the ensemble -- the three blend weights, the clip
bound -- was selected to minimise out-of-fold log loss on pristine training
volumes. The leaderboard says that is not where the test set is. Submission 3
scored 0.2695 against a cross-validated 0.2498, and submission 2 scored 0.3420
against 0.2736, so there is a real and repeatable offset in the same direction
both times.

Optimising at sigma=0 and shipping to a shifted distribution is a specific,
correctable mistake, and it is the cheapest one left: it costs compute only,
touches no model weights, and needs no retraining.

Two things happen here.

First, locate the test set. Each stream is re-scored on volumes resampled
through progressively coarser native grids, which gives the blend's log loss as
a function of simulated acquisition shift. The point on that curve matching the
observed leaderboard score is our best estimate of where the test data sits.
Both leaderboard results are used, so the estimate is anchored twice rather
than fitted to one number.

Second, re-select the weights and clip to minimise loss at that point rather
than at zero. Reported alongside the sigma=0 optimum so the trade is explicit:
if a choice is much worse on pristine data for a small gain under shift, that
is worth seeing rather than hiding inside a single summary number.

An honest caveat on what this can and cannot establish. Selecting parameters at
a shifted operating point and then reporting the loss at that same point is
in-sample, so those numbers are optimistic in the usual way. What the procedure
buys is not a better estimate but a better *choice* -- the parameters end up
suited to the distribution we are actually scored on. Only the leaderboard can
confirm it, which is the same position every robustness change here has been in.

Usage:
    python scripts/calibrate_for_shift.py
"""

from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dat.cnn import load_weights as load_cnn  # noqa: E402
from dat.cnn import predict_logits  # noqa: E402
from dat.features import extract, load_rois  # noqa: E402
from dat.slab import SlabNet, make_slab  # noqa: E402
from dat.validation import grouped_folds, infer_center  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))

# Simulated native spacings, as in the augmentation. 2.0 is the grid we are on,
# so it is the unshifted case.
SPACINGS = (2.0, 2.46, 3.0, 3.5, 3.9, 4.42)

# Observed leaderboard results paired with the cross-validated score of the
# model that produced them.
LEADERBOARD = [
    ("submission 2", 0.2736, 0.3420),
    ("submission 3", 0.2498, 0.2695),
]

SHIPPED_WEIGHTS = (0.30, 0.15, 0.55)  # classical, fine CNN, slab
SHIPPED_CLIP = 0.005
CLIP_GRID = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)


def resample_batch(block: np.ndarray, spacing: float, base: float, device: str) -> np.ndarray:
    """Round trip a batch of volumes through a coarser grid."""
    if spacing <= base:
        return block
    t = torch.from_numpy(block).unsqueeze(1).to(device)
    coarse = torch.nn.functional.interpolate(
        t, scale_factor=base / spacing, mode="trilinear", align_corners=False
    )
    back = torch.nn.functional.interpolate(
        coarse, size=t.shape[2:], mode="trilinear", align_corners=False
    )
    return back.squeeze(1).cpu().numpy()


def main() -> None:
    from sklearn.metrics import log_loss, roc_auc_score

    import calibrate as C

    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    folds = list(grouped_folds(pd.Series(y), infer_center(geometry)))
    cols = [c for c in pd.read_csv(DATA_DIR / "features.csv").columns if c != "uid"]

    cache_path = DATA_DIR / "shift_oof.npz"
    if cache_path.exists():
        with np.load(cache_path) as z:
            P = {k: z[k] for k in z.files}
        print(f"Loaded per-stream predictions from {cache_path.name}")
    else:
        print(f"Extracting classical features at {len(SPACINGS)} spacings...")
        feats = {}
        for sp in SPACINGS:
            rows = []
            for start in range(0, coarse.shape[0], 64):
                block = resample_batch(
                    np.asarray(coarse[start : start + 64], dtype=np.float32), sp, 2.0, device
                )
                rows.extend(extract(v, rois) for v in block)
            feats[sp] = np.nan_to_num(
                pd.DataFrame(rows)[cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
            )
            print(f"  spacing {sp}mm features done", flush=True)

        # Every model is fitted once, on unshifted training data, exactly as
        # shipped. Only what it is evaluated on changes.
        X0 = feats[SPACINGS[0]]

        print("Scoring every stream at each spacing...")
        P = {}
        for sp in SPACINGS:
            cls = np.zeros(len(y))
            cnn = np.zeros(len(y))
            slab = np.zeros(len(y))
            Xs = feats[sp]

            for k, (tr, va) in enumerate(folds, start=1):
                members = []
                for name in ("lgbm", "logreg"):
                    m = C.BASE_MODELS[name]()
                    m.fit(X0[tr], y[tr])
                    members.append(m)
                cls[va] = np.mean([m.predict_proba(Xs[va])[:, 1] for m in members], axis=0)

                fm = load_cnn(DATA_DIR / f"cnnblur_fold{k}_seed0.pt", device=device)
                fb = resample_batch(
                    np.asarray(fine[va], dtype=np.float32), sp, 1.5, device
                )
                cnn[va] = 1.0 / (1.0 + np.exp(-predict_logits(fm, fb, device)))

                sm = SlabNet()
                sm.load_state_dict(
                    torch.load(DATA_DIR / f"slab_mr_fold{k}_seed0.pt", map_location=device, weights_only=True)
                )
                sm.to(device).eval()
                sl = []
                for start in range(0, len(va), 64):
                    blk = resample_batch(
                        np.asarray(coarse[va[start : start + 64]], dtype=np.float32), sp, 2.0, device
                    )
                    sl.extend(make_slab(v, rois, axis=2, slices=30, size=72) for v in blk)
                with torch.no_grad():
                    t = torch.from_numpy(np.stack(sl)).unsqueeze(1).to(device)
                    z = 0.5 * (sm(t) + sm(torch.flip(t, dims=[2])))
                slab[va] = 1.0 / (1.0 + np.exp(-z.cpu().numpy()))

            P[f"cls_{sp}"] = cls
            P[f"cnn_{sp}"] = cnn
            P[f"slab_{sp}"] = slab
            print(f"  spacing {sp}mm done", flush=True)
        np.savez_compressed(cache_path, **P)
        print(f"Cached to {cache_path.name}")

    def blend(sp, w, clip):
        p = w[0] * P[f"cls_{sp}"] + w[1] * P[f"cnn_{sp}"] + w[2] * P[f"slab_{sp}"]
        return np.clip(p, max(clip, 1e-6), 1 - max(clip, 1e-6))

    print("\nShipped blend, by simulated acquisition spacing:")
    print(f"{'spacing':>9} {'log loss':>10} {'auc':>8}")
    curve = {}
    for sp in SPACINGS:
        p = blend(sp, SHIPPED_WEIGHTS, SHIPPED_CLIP)
        curve[sp] = log_loss(y, p, labels=[0, 1])
        print(f"{sp:9.2f} {curve[sp]:10.4f} {roc_auc_score(y, p):8.4f}")

    print("\nWhere does the leaderboard sit on that curve?")
    for name, cv, lb in LEADERBOARD:
        # Scale the observed leaderboard score by the ratio of this model's CV
        # to that model's CV, so both submissions are expressed on one curve.
        target = lb * (curve[SPACINGS[0]] / cv)
        above = [s for s in SPACINGS if curve[s] >= target]
        est = min(above) if above else SPACINGS[-1]
        print(f"  {name}: cv {cv:.4f} -> lb {lb:.4f}, equivalent spacing ~{est:.2f}mm")

    print("\nRe-selecting weights and clip at each operating point:")
    print(f"{'target':>10} {'weights':>22} {'clip':>7} {'loss there':>11} {'loss at 2.0':>12}")
    grid = [
        (round(a, 2), round(b, 2), round(1 - a - b, 2))
        for a in np.arange(0.10, 0.55, 0.05)
        for b in np.arange(0.00, 0.35, 0.05)
        if 0.2 <= 1 - a - b <= 0.8
    ]
    for label, targets in (
        ("2.0mm", (2.0,)),
        ("3.0mm", (3.0,)),
        ("3.5mm", (3.5,)),
        ("averaged", SPACINGS),
    ):
        best = (np.inf, None, None)
        for w in grid:
            for clip in CLIP_GRID:
                loss = np.mean([log_loss(y, blend(s, w, clip), labels=[0, 1]) for s in targets])
                if loss < best[0]:
                    best = (loss, w, clip)
        _, w, clip = best
        here = np.mean([log_loss(y, blend(s, w, clip), labels=[0, 1]) for s in targets])
        native = log_loss(y, blend(2.0, w, clip), labels=[0, 1])
        print(f"{label:>10} {str(w):>22} {clip:7.3f} {here:11.4f} {native:12.4f}")

    print(f"\nshipped {SHIPPED_WEIGHTS} clip {SHIPPED_CLIP}: "
          f"{log_loss(y, blend(2.0, SHIPPED_WEIGHTS, SHIPPED_CLIP), labels=[0, 1]):.4f} at 2.0mm")


if __name__ == "__main__":
    main()
