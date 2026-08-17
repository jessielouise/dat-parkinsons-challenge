"""Train on a few centres, test on the rest -- and see if adversarial training helps.

Leave-one-centre-out matches 5-fold on this data, no drop, which is why every
transfer-targeted idea has been unmeasurable here. But LOCO leaves *six* centres
in training, and six French SPECT sites apparently span enough variation that a
seventh is not a surprise. Cut training to three and the shift becomes real.

That gives a gate for domain-adversarial training that does not require spending
a submission. The pattern is the one that has worked three times on this
project: a change that ties under ordinary validation and wins under a
deliberately harsher condition is worth shipping, and blur augmentation,
hottest-voxel SBRs and the multi-resolution slab were all shipped on exactly
that evidence.

Two arms, identical in every other respect -- same slabs, same folds, same
schedule, same seed:

  - plain: the shipped SlabNet
  - dann:  the same trunk with a centre-prediction head behind gradient
           reversal, so the trunk is pushed toward features that cannot identify
           the centre

Read the held-out columns, not the training ones. The question is not which
model fits the training centres better; it is which one survives a centre it has
never seen.

Usage:
    python scripts/domain_shift.py
    python scripts/domain_shift.py --lambda-max 0.3 --n-train 3
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from dat.cnn import NATIVE_SPACINGS  # noqa: E402
from dat.domain import DomainAdversarial, lambda_schedule  # noqa: E402
from dat.features import load_rois  # noqa: E402
from dat.slab import SLAB_SIZE, SLAB_SLICES, SlabNet, augment2d, make_slab  # noqa: E402
from dat.validation import infer_center, report  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))
ARCH = {"widths": (16, 32, 64), "blocks": (2, 2, 3), "dropout": 0.3}


def build_levels(cache, rois, device):
    levels = []
    for sp in (2.0,) + tuple(s for s in NATIVE_SPACINGS if s > 2.0):
        rows = []
        for start in range(0, cache.shape[0], 64):
            block = np.asarray(cache[start : start + 64], dtype=np.float32)
            if sp > 2.0:
                t = torch.from_numpy(block.copy()).unsqueeze(1).to(device)
                c = torch.nn.functional.interpolate(
                    t, scale_factor=2.0 / sp, mode="trilinear", align_corners=False
                )
                t = torch.nn.functional.interpolate(
                    c, size=t.shape[2:], mode="trilinear", align_corners=False
                )
                block = t.squeeze(1).cpu().numpy()
            rows.extend(
                make_slab(v, rois, axis=2, slices=SLAB_SLICES, size=SLAB_SIZE) for v in block
            )
        levels.append(np.stack(rows))
    return levels


def train(levels, y, dom, idx, device, epochs, dann, lambda_max, seed=0, batch=32, lr=1e-3):
    torch.manual_seed(seed)
    slab = SlabNet(**ARCH).to(device)
    model = DomainAdversarial(slab, n_domains=int(dom.max()) + 1).to(device) if dann else slab
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, len(idx) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.25
    )
    bce = torch.nn.BCEWithLogitsLoss()
    ce = torch.nn.CrossEntropyLoss()
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    yt = torch.from_numpy(y).to(device)
    dt = torch.from_numpy(dom).long().to(device)

    model.train()
    total_steps = epochs * steps
    for ep in range(epochs):
        order = rng.permutation(idx)
        for s in range(steps):
            b = np.sort(order[s * batch : (s + 1) * batch])
            if len(b) == 0:
                continue
            pick = rng.integers(len(levels), size=len(b))
            xb = torch.from_numpy(np.stack([levels[p][i] for p, i in zip(pick, b)]))
            xb = augment2d(xb.unsqueeze(1).to(device), generator=gen)
            bt = torch.from_numpy(b).to(device)
            opt.zero_grad(set_to_none=True)
            if dann:
                lam = lambda_schedule(ep * steps + s, total_steps, lambda_max)
                logit, dlogit = model(xb, lam)
                loss = bce(logit, yt[bt]) + ce(dlogit, dt[bt])
            else:
                loss = bce(model(xb), yt[bt])
            loss.backward()
            opt.step()
            sched.step()
    return model.slab if dann else model


@torch.no_grad()
def score(slab, X, idx, device):
    slab.eval()
    out = []
    for i in range(0, len(idx), 64):
        xb = torch.from_numpy(X[idx[i : i + 64]]).unsqueeze(1).to(device)
        out.append((0.5 * (slab(xb) + slab(torch.flip(xb, dims=[2])))).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=3, help="How many centres to train on.")
    ap.add_argument("--lambda-max", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seeds", type=int, default=2,
                    help="Averaged, because one training run of this size is worth ~0.002.")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"]
    y = (
        pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
        .set_index("uid")["is_pathologic"]
        .reindex(uids)
        .to_numpy()
        .astype(np.float32)
    )
    geometry = pd.read_csv(DATA_DIR / "geometry.csv").set_index("uid").reindex(uids).reset_index()
    centers = infer_center(geometry)
    codes, uniq = pd.factorize(centers)
    rois = load_rois(REPO / "rois_reg.npz")
    cache = np.load(DATA_DIR / "cache_train_reg.npy", mmap_mode="r")

    print(f"device={device}  centres={list(uniq)}")
    print("Building multires levels...", flush=True)
    levels = build_levels(cache, rois, device)
    native = levels[0]

    # Train on the largest n centres, hold out the rest. Largest first so the
    # training set stays big enough to fit at all -- the point is to shrink the
    # variety of scanners, not the amount of data.
    sizes = pd.Series(centers).value_counts()
    train_centers = list(sizes.index[: args.n_train])
    held = ~centers.isin(train_centers).to_numpy()
    tr = np.where(~held)[0]
    te = np.where(held)[0]
    print(f"train on {train_centers} (n={len(tr)})")
    print(f"test on  {[c for c in uniq if c not in train_centers]} (n={len(te)})\n")

    # Domain labels must be dense over the training centres only.
    dom = pd.factorize(centers[~held])[0]
    dom_full = np.zeros(len(y), dtype=np.int64)
    dom_full[tr] = dom

    t0 = time.time()
    results = {}
    for arm in ("plain", "dann"):
        zs = []
        for seed in range(args.seeds):
            slab = train(levels, y, dom_full, tr, device, args.epochs,
                         dann=(arm == "dann"), lambda_max=args.lambda_max, seed=seed)
            zs.append(score(slab, native, te, device))
        z = np.mean(zs, axis=0)
        s = report(y[te], 1 / (1 + np.exp(-z)))
        results[arm] = (s, z)
        print(f"{arm:6s} held-out centres: log_loss {s['log_loss']:.4f}  auc {s['auc']:.4f}"
              f"   [{time.time() - t0:.0f}s]", flush=True)

    (sp, zp), (sd, zd) = results["plain"], results["dann"]
    yt = y[te]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(yt), size=(4000, len(yt)))

    def bl(z):
        p = np.clip(1 / (1 + np.exp(-z)), 1e-9, 1 - 1e-9)
        return (-(yt * np.log(p) + (1 - yt) * np.log(1 - p)))[idx].mean(axis=1)

    d = bl(zd) - bl(zp)
    lo, hi = np.percentile(d, [2.5, 97.5])
    verdict = "BETTER" if hi < 0 else ("WORSE" if lo > 0 else "TIE")
    print(f"\ndann vs plain on unseen centres: {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
          f"  {verdict}")
    print(f"auc {sp['auc']:.4f} -> {sd['auc']:.4f}  ({sd['auc'] - sp['auc']:+.4f})")


if __name__ == "__main__":
    main()
