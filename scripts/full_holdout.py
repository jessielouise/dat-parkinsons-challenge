"""Rebuild every stream without a center, then score that center once.

The previous measurement (scripts/holdout_center.py) nested only the choices
made *from* out-of-fold predictions -- blend weights and the clip bound -- and
found +0.0064 of optimism, a third of the gap between cross-validation and the
leaderboard. It could not touch anything baked into the predictions themselves.

This goes further: for each center, all three streams are retrained from
scratch on the other centers only, the blend is chosen without that center, and
the center is scored once. Nothing about the held-out data touches any fitted
parameter or any blend choice.

Two honest limits on what this can establish.

It still cannot re-derive the expensive decisions. The feature set, the
architectures, the epoch counts and the slab geometry were all chosen against
this same cross-validation, and re-selecting them per center would mean redoing
the whole project seven times. Those remain baked in.

And it confounds selection bias with training-set size. Holding out 2.46
removes 528 scans, 39% of the data, which hurts for reasons that have nothing to
do with optimism. The small centers are the clean read: 1.47, 3.3, -1.0 and 2.4
cost 2-11% of the data each, so a drop there is much more likely to be bias
than starvation. Both are reported per center so the two can be told apart.

Usage:
    python scripts/full_holdout.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dat.cnn import DaTNet, augment, predict_logits  # noqa: E402
from dat.features import load_rois  # noqa: E402
from dat.slab import SlabNet, augment2d, make_slab  # noqa: E402
from dat.validation import infer_center  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))
CLIP_GRID = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)
SPACINGS = (2.0, 2.46, 3.0, 3.3, 3.9, 4.42)


def train_cnn(X, y, idx, device, epochs=40, batch=16, lr=3e-4, seed=0):
    torch.manual_seed(seed)
    model = DaTNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, len(idx) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.25)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    yt = torch.from_numpy(y).to(device)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(idx)
        for s in range(steps):
            b = np.sort(order[s * batch : (s + 1) * batch])
            if not len(b):
                continue
            xb = torch.from_numpy(X[b].astype(np.float32)).unsqueeze(1).to(device)
            xb = augment(xb, generator=gen, blur=True)
            loss = loss_fn(model(xb), yt[torch.from_numpy(b).to(device)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return model


def train_slab(levels, y, idx, device, epochs=80, batch=32, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    model = SlabNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, len(idx) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.25)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    yt = torch.from_numpy(y).to(device)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(idx)
        for s in range(steps):
            b = np.sort(order[s * batch : (s + 1) * batch])
            if not len(b):
                continue
            pick = rng.integers(len(levels), size=len(b))
            xb = torch.from_numpy(np.stack([levels[p][i] for p, i in zip(pick, b)]))
            xb = augment2d(xb.unsqueeze(1).to(device), generator=gen)
            loss = loss_fn(model(xb), yt[torch.from_numpy(b).to(device)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return model


def main() -> None:
    from sklearn.metrics import log_loss, roc_auc_score

    import calibrate as C

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rois = load_rois()
    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"]
    y = (
        pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
        .set_index("uid")["is_pathologic"]
        .reindex(uids)
        .to_numpy()
    )
    yf = y.astype(np.float32)
    geometry = pd.read_csv(DATA_DIR / "geometry.csv").set_index("uid").reindex(uids).reset_index()
    centers = infer_center(geometry).to_numpy()

    feats = pd.read_csv(DATA_DIR / "features.csv")
    cols = [c for c in feats.columns if c != "uid"]
    Xc = np.nan_to_num(feats[cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    print("Loading caches...", flush=True)
    coarse = np.load(DATA_DIR / "cache_train_reg.npy", mmap_mode="r")
    fine = np.empty(np.load(DATA_DIR / "cache_train_hr_reg.npy", mmap_mode="r").shape, dtype=np.float16)
    src = np.load(DATA_DIR / "cache_train_hr_reg.npy", mmap_mode="r")
    for i in range(0, src.shape[0], 100):
        fine[i : i + 100] = np.asarray(src[i : i + 100], dtype=np.float16)

    print("Building multires slab levels...", flush=True)
    levels = []
    for sp in SPACINGS:
        rows = []
        for start in range(0, coarse.shape[0], 64):
            blk = np.asarray(coarse[start : start + 64], dtype=np.float32)
            if sp > 2.0:
                t = torch.from_numpy(blk).unsqueeze(1).to(device)
                c2 = torch.nn.functional.interpolate(t, scale_factor=2.0 / sp, mode="trilinear", align_corners=False)
                blk = torch.nn.functional.interpolate(c2, size=t.shape[2:], mode="trilinear", align_corners=False).squeeze(1).cpu().numpy()
            rows.extend(make_slab(v, rois, axis=2, slices=30, size=72) for v in blk)
        levels.append(np.stack(rows))
    print(f"  {len(levels)} levels", flush=True)

    # Existing out-of-fold predictions, used only to choose blend weights on the
    # centers that are NOT held out.
    z = np.load(DATA_DIR / "shift_oof.npz")
    oof = np.stack([z["cls_2.0"], z["cnn_2.0"], z["slab_2.0"]])
    grid = [
        (round(float(a), 2), round(float(b), 2), round(float(1 - a - b), 2))
        for a in np.arange(0, 1.01, 0.05)
        for b in np.arange(0, 1.01 - a, 0.05)
    ]

    honest = np.zeros(len(y))
    rows = []
    start_all = time.time()
    for c in sorted(set(centers)):
        held = centers == c
        rest = np.flatnonzero(~held)
        held_idx = np.flatnonzero(held)
        t0 = time.time()

        members = []
        for name in ("lgbm", "logreg"):
            m = C.BASE_MODELS[name]()
            m.fit(Xc[rest], y[rest])
            members.append(m)
        p_cls = np.mean([m.predict_proba(Xc[held_idx])[:, 1] for m in members], axis=0)

        cnn = train_cnn(fine, yf, rest, device)
        p_cnn = 1.0 / (1.0 + np.exp(-predict_logits(cnn, fine[held_idx], device)))

        slab = train_slab(levels, yf, rest, device)
        with torch.no_grad():
            t = torch.from_numpy(levels[0][held_idx]).unsqueeze(1).to(device)
            zz = 0.5 * (slab(t) + slab(torch.flip(t, dims=[2])))
        p_slab = 1.0 / (1.0 + np.exp(-zz.cpu().numpy()))

        # Blend chosen on the other centers only.
        best = (np.inf, None, None)
        for w in grid:
            for clip in CLIP_GRID:
                p = np.tensordot(np.array(w), oof[:, ~held], axes=1)
                b = max(clip, 1e-6)
                loss = log_loss(y[~held], np.clip(p, b, 1 - b), labels=[0, 1])
                if loss < best[0]:
                    best = (loss, w, clip)
        _, w, clip = best
        b = max(clip, 1e-6)
        honest[held_idx] = np.clip(w[0] * p_cls + w[1] * p_cnn + w[2] * p_slab, b, 1 - b)

        ll = log_loss(y[held], honest[held_idx], labels=[0, 1]) if len(set(y[held])) > 1 else float("nan")
        shipped = np.clip(0.30 * oof[0][held] + 0.15 * oof[1][held] + 0.55 * oof[2][held], 5e-3, 1 - 5e-3)
        cv_ll = log_loss(y[held], shipped, labels=[0, 1]) if len(set(y[held])) > 1 else float("nan")
        lost = held.sum() / len(y)
        rows.append((c, held.sum(), lost, cv_ll, ll, ll - cv_ll))
        print(f"  {str(c):>6} n={held.sum():4d} ({lost:4.0%} of data)  cv {cv_ll:.4f} -> honest {ll:.4f}  "
              f"{ll - cv_ll:+.4f}   [{(time.time() - t0) / 60:.1f} min]", flush=True)

    print(f"\n{'center':>7} {'n':>5} {'data lost':>10} {'cv':>8} {'honest':>8} {'delta':>8}")
    for c, n, lost, a, bb, d in rows:
        print(f"{str(c):>7} {n:5d} {lost:9.0%} {a:8.4f} {bb:8.4f} {d:+8.4f}")

    pooled = log_loss(y, honest, labels=[0, 1])
    shipped_all = np.clip(0.30 * oof[0] + 0.15 * oof[1] + 0.55 * oof[2], 5e-3, 1 - 5e-3)
    print(f"\npooled honest : {pooled:.4f}  auc {roc_auc_score(y, honest):.4f}")
    print(f"pooled cv     : {log_loss(y, shipped_all, labels=[0, 1]):.4f}  auc {roc_auc_score(y, shipped_all):.4f}")
    print(f"leaderboard   : 0.2695  auc 0.9526")

    small = [r for r in rows if r[2] <= 0.12]
    if small:
        wn = sum(r[1] for r in small)
        avg = sum(r[5] * r[1] for r in small) / wn
        print(f"\nsmall centers only (<=12% of data, n={wn}): mean delta {avg:+.4f}")
        print("  these lose little training data, so their drop is mostly bias")
    print(f"\ntotal {(time.time() - start_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
