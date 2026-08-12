"""Score a candidate slab against the shipped one, standalone and in the blend.

Standalone log loss is not the decision, and three results say so. Seed
ensembling, geometric TTA and label smoothing all improved the slab's own
number; the first two changed the blend by nothing and the third made it 0.0124
worse. The slab carries 0.60 of the blend and correlates 0.92 with the 3D CNN,
so a variant can look better alone and add nothing once the other two streams
have had their say -- a three-stream blend already supplies the averaging that
within-stream averaging supplies, and its fitted weights and clip already
supply the calibration that label smoothing supplies.

So the number to read is the paired bootstrap on the blend difference. A CI
that straddles zero is a tie, and ties do not ship.

Two blends are reported for each candidate. At the shipped weights, which is
what swapping the stream into the current submission would actually do; and at
re-optimised weights, which says whether the candidate would earn a different
allocation. Prefer the first: re-optimising is exactly where the +0.0058 of
measured selection bias lives.

The classical stream is the nested one -- calibration fitted strictly inside
each outer fold -- because that is the only honest version. It is deterministic
given the features and the fold seed, so it is cached after the first run.

Usage:
    python scripts/blend_variant.py --cnn cnnblur --base slab_deepblk slab_ls
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from dat.calibration import apply_clip, best_clip  # noqa: E402
from dat.validation import infer_center, report  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))

# What is in submission/assets/ensemble.json, in stream order:
# classical features, the 3D CNN on the fine grid, the 2D slab.
SHIPPED_W = (0.25, 0.15, 0.60)
SHIPPED_CLIP = 0.005
# 0.05 rather than 0.1: the shipped weights sit on a 0.05 grid, and a coarser
# one cannot express them.
WEIGHT_GRID = tuple(np.round(np.arange(0.0, 1.001, 0.05), 3))
CLIP_GRID = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)


def load_stream(tag: str, uids: pd.Series) -> np.ndarray:
    """Probabilities for one stream, aligned to the shared uid order.

    Every `*_oof.csv` is written against the row order of cache_train.csv, but
    aligning on uid rather than trusting that order is what makes a stream
    written by a different script safe to blend.
    """
    path = DATA_DIR / f"{tag}_oof.csv"
    if not path.exists():
        raise SystemExit(f"No {path}. Train that variant first.")
    o = pd.read_csv(path).set_index("uid")["logit"].reindex(uids)
    if o.isna().any():
        raise SystemExit(f"{path.name} does not cover every uid")
    return 1.0 / (1.0 + np.exp(-o.to_numpy()))


def classical_oof(uids: pd.Series, y: np.ndarray) -> np.ndarray:
    import calibrate as C

    feats = pd.read_csv(DATA_DIR / "features.csv")
    geometry = pd.read_csv(DATA_DIR / "geometry.csv")
    df = (
        feats.merge(geometry[["uid", "zoom_x"]], on="uid")
        .set_index("uid")
        .reindex(uids)
        .reset_index()
    )
    cols = [c for c in feats.columns if c != "uid"]
    X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    p, _ = C.nested_oof(X, y, infer_center(df), method="none", blend=True)
    return p


def best_weights(y, streams):
    """The best point on the simplex, with the clip chosen jointly at each."""
    best = (np.inf, None, None)
    for a in WEIGHT_GRID:
        for b in WEIGHT_GRID:
            if a + b > 1.0 + 1e-9:
                continue
            c = round(1.0 - a - b, 3)
            raw = a * streams[0] + b * streams[1] + c * streams[2]
            clip, _ = best_clip(y, raw, grid=CLIP_GRID)
            s = report(y, apply_clip(raw, clip))["log_loss"]
            if s < best[0]:
                best = (s, (float(a), float(b), float(c)), clip)
    return best


def paired_ci(y, p_new, p_old, n=4000, seed=0):
    """Paired bootstrap on the log-loss difference, resampling scans."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))

    def bl(p):
        return (-(y * np.log(p) + (1 - y) * np.log(1 - p)))[idx].mean(axis=1)

    d = bl(p_new) - bl(p_old)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return d.mean(), lo, hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates", nargs="+", help="Slab tags to test, without the _oof.csv suffix.")
    ap.add_argument("--cnn", default="cnnblur", help="Tag of the 3D CNN stream.")
    ap.add_argument("--base", default="slab_deepblk", help="Tag of the slab being replaced.")
    ap.add_argument("--recompute-classical", action="store_true",
                    help="Ignore the cached nested classical stream and refit it.")
    args = ap.parse_args()

    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"]
    y = (
        pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
        .set_index("uid")["is_pathologic"]
        .reindex(uids)
        .to_numpy()
    )

    cache = DATA_DIR / "classical_nested_oof.npy"
    if cache.exists() and not args.recompute_classical:
        cls = np.load(cache)
    else:
        print("Recomputing the nested classical stream (a minute or two)...", flush=True)
        cls = classical_oof(uids, y)
        np.save(cache, cls)
    cnn = load_stream(args.cnn, uids)
    base = load_stream(args.base, uids)

    print(f"\n{'stream':24s} {'log_loss':>9s} {'auc':>7s} {'corr w/ base':>13s}")
    for name, p in (("classical", cls), (args.cnn, cnn), (args.base + " (base)", base)):
        s = report(y, np.clip(p, 1e-6, 1 - 1e-6))
        print(f"{name:24s} {s['log_loss']:9.4f} {s['auc']:7.4f} {np.corrcoef(p, base)[0, 1]:13.4f}")

    def blend(slab, w=SHIPPED_W, clip=SHIPPED_CLIP):
        return apply_clip(w[0] * cls + w[1] * cnn + w[2] * slab, clip)

    p_base = blend(base)
    s = report(y, p_base)
    print(f"\nshipped weights {SHIPPED_W} clip {SHIPPED_CLIP}")
    print(f"  base blend             {s['log_loss']:.4f} / {s['auc']:.4f}")
    bl, bw, bc = best_weights(y, (cls, cnn, base))
    print(f"  base, re-optimised     {bl:.4f}  at {bw} clip {bc:g}")

    for tag in args.candidates:
        cand = load_stream(tag, uids)
        s_alone = report(y, np.clip(cand, 1e-6, 1 - 1e-6))
        p_new = blend(cand)
        s_new = report(y, p_new)
        m, lo, hi = paired_ci(y, p_new, p_base)
        verdict = "BETTER" if hi < 0 else ("WORSE" if lo > 0 else "TIE")
        nl, nw, nc = best_weights(y, (cls, cnn, cand))
        print(f"\n--- {tag} ---")
        print(f"  standalone             {s_alone['log_loss']:.4f} / {s_alone['auc']:.4f}"
              f"   corr with base {np.corrcoef(cand, base)[0, 1]:.4f}")
        print(f"  swapped in             {s_new['log_loss']:.4f} / {s_new['auc']:.4f}")
        print(f"  vs base blend          {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  {verdict}")
        print(f"  re-optimised           {nl:.4f}  at {nw} clip {nc:g}")


if __name__ == "__main__":
    main()
