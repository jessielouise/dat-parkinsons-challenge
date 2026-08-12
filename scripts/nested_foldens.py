"""Measure fold-model ensembling honestly, instead of shipping it on prior.

N6 was listed as unmeasurable, and against the existing out-of-fold predictions
it is: four of five fold models saw any given training scan, so averaging them
over the training set leaks. That is a fact about *those* predictions, not about
the idea, and the idea is testable one level up.

For each center in turn: hold it out entirely, build five grouped folds inside
what remains, train five models and average their logits on the held-out center,
and separately train one model on all of what remains. Both are scored on a
center neither ever saw. That is exactly the comparison the shipped bundle makes
-- five models at 80% versus one at 100% -- with nothing held out data touching
either.

Cost is 6 trainings per center, 42 in total. The multi-resolution levels are
built once and reused, which is most of the wall clock.

Only the slab is measured here. It carries 0.60 of the blend against the 3D
CNN's 0.15, and the CNN is roughly six times slower to train, so this answers
most of the question for a sixth of the compute. If the slab result is a clear
win the CNN is worth measuring the same way.

Usage:
    python scripts/nested_foldens.py
    python scripts/nested_foldens.py --epochs 80 --blocks 2,2,3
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
from dat.features import load_rois  # noqa: E402
from dat.slab import SLAB_SIZE, SLAB_SLICES, SlabNet, augment2d, make_slab  # noqa: E402
from dat.validation import grouped_folds, infer_center, report  # noqa: E402

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))


def build_levels(cache, rois, device, slices, size, base=2.0):
    """Slabs at every native spacing, matching the shipped training recipe."""
    levels = []
    for sp in (base,) + tuple(s for s in NATIVE_SPACINGS if s > base):
        rows = []
        for start in range(0, cache.shape[0], 64):
            block = np.asarray(cache[start : start + 64], dtype=np.float32)
            if sp > base:
                t = torch.from_numpy(block.copy()).unsqueeze(1).to(device)
                c = torch.nn.functional.interpolate(
                    t, scale_factor=base / sp, mode="trilinear", align_corners=False
                )
                t = torch.nn.functional.interpolate(
                    c, size=t.shape[2:], mode="trilinear", align_corners=False
                )
                block = t.squeeze(1).cpu().numpy()
            rows.extend(make_slab(v, rois, axis=2, slices=slices, size=size) for v in block)
        levels.append(np.stack(rows))
        print(f"  level {sp}mm built", flush=True)
    return levels


def train(levels, y, idx, device, arch, epochs, batch=32, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    model = SlabNet(**arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, len(idx) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.25
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    yt = torch.from_numpy(y).to(device)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(idx)
        for s in range(0, len(order) - batch + 1, batch):
            b = order[s : s + batch]
            # One spacing per batch, as in training: a scan comes from one
            # acquisition, so mixing levels within a batch would model a
            # scanner that does not exist.
            lvl = levels[rng.integers(len(levels))]
            xb = torch.from_numpy(lvl[b]).unsqueeze(1).to(device)
            xb = augment2d(xb, generator=gen)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yt[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def logits(model, X, device):
    out = []
    for i in range(0, len(X), 64):
        xb = torch.from_numpy(X[i : i + 64]).unsqueeze(1).to(device)
        out.append((0.5 * (model(xb) + model(torch.flip(xb, dims=[2])))).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80, help="Matches the shipped slab.")
    ap.add_argument("--widths", default="16,32,64")
    ap.add_argument("--blocks", default="2,2,3")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--slices", type=int, default=SLAB_SLICES)
    ap.add_argument("--size", type=int, default=SLAB_SIZE)
    args = ap.parse_args()
    arch = {
        "widths": tuple(int(w) for w in args.widths.split(",")),
        "blocks": tuple(int(b) for b in args.blocks.split(",")),
        "dropout": args.dropout,
    }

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
    center = infer_center(geometry)
    rois = load_rois(REPO / "rois_reg.npz")
    cache = np.load(DATA_DIR / "cache_train_reg.npy", mmap_mode="r")

    print(f"device={device}  epochs={args.epochs}  arch={arch['widths']}/{arch['blocks']}")
    print("Building multires levels...", flush=True)
    levels = build_levels(cache, rois, device, args.slices, args.size)
    native = levels[0]

    z_ens = np.zeros(len(y))
    z_ref = np.zeros(len(y))
    t0 = time.time()
    for c in sorted(set(center)):
        held = np.where((center == c).to_numpy())[0]
        rest = np.where((center != c).to_numpy())[0]

        # Five fold models, each fitted on 80% of what remains.
        inner = list(grouped_folds(pd.Series(y[rest]), center.iloc[rest].reset_index(drop=True)))
        member = []
        for k, (tr, _) in enumerate(inner):
            m = train(levels, y, rest[tr], device, arch, args.epochs, seed=k)
            member.append(logits(m, native[held], device))
        z_ens[held] = np.mean(member, axis=0)

        # One model fitted on all of what remains, which is what ships today.
        m = train(levels, y, rest, device, arch, args.epochs, seed=0)
        z_ref[held] = logits(m, native[held], device)

        e = report(y[held], 1 / (1 + np.exp(-z_ens[held])))
        r = report(y[held], 1 / (1 + np.exp(-z_ref[held])))
        print(f"  center {c:>6}  n={len(held):4d}  refit {r['log_loss']:.4f}  "
              f"fold-ens {e['log_loss']:.4f}  {e['log_loss'] - r['log_loss']:+.4f}"
              f"   [{time.time() - t0:.0f}s]", flush=True)

    pe = 1 / (1 + np.exp(-z_ens))
    pr = 1 / (1 + np.exp(-z_ref))
    se, sr = report(y, pe), report(y, pr)
    print(f"\npooled refit      {sr['log_loss']:.4f} / {sr['auc']:.4f}")
    print(f"pooled fold-ens   {se['log_loss']:.4f} / {se['auc']:.4f}")

    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), size=(4000, len(y)))

    def bl(p):
        return (-(y * np.log(p) + (1 - y) * np.log(1 - p)))[idx].mean(axis=1)

    d = bl(pe) - bl(pr)
    lo, hi = np.percentile(d, [2.5, 97.5])
    verdict = "BETTER" if hi < 0 else ("WORSE" if lo > 0 else "TIE")
    print(f"fold-ens vs refit {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  {verdict}")
    np.savez(DATA_DIR / "nested_foldens.npz", z_ens=z_ens, z_ref=z_ref, y=y)


if __name__ == "__main__":
    main()
