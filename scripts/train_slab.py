"""Train the 2D slab model under the same grouped folds as everything else.

Same fold partition as the classical model and both 3D CNNs, which is what
keeps every out-of-fold file blendable: each scan is scored by models that
never saw it, under an identical split.

The slab cache is built inline rather than written to disk. It is 1362 x 72 x 72
floats -- about 28MB -- so recomputing it costs less than managing another
artifact.

Usage:
    python scripts/train_slab.py
    python scripts/train_slab.py --epochs 60 --seeds 2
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dat.features import load_rois  # noqa: E402
from dat.slab import PLANES, SLAB_SIZE, SLAB_SLICES, SlabNet, augment2d, make_slab  # noqa: E402
from dat.validation import grouped_folds, infer_center, report  # noqa: E402


def train_one(X, y, train_idx, epochs, batch_size, lr, device, seed):
    torch.manual_seed(seed)
    model = SlabNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, len(train_idx) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.25)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    yt = torch.from_numpy(y).to(device)

    model.train()
    for epoch in range(epochs):
        order = rng.permutation(train_idx)
        total = 0.0
        for s in range(steps):
            idx = np.sort(order[s * batch_size : (s + 1) * batch_size])
            if len(idx) == 0:
                continue
            xb = torch.from_numpy(X[idx]).unsqueeze(1).to(device)
            xb = augment2d(xb, generator=gen)
            loss = loss_fn(model(xb), yt[torch.from_numpy(idx).to(device)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach().item()
        if (epoch + 1) % 10 == 0:
            print(f"    epoch {epoch + 1}/{epochs}  loss={total / steps:.4f}", flush=True)
    return model


@torch.no_grad()
def predict(model, X, device, batch_size=64):
    """Mirror-averaged in logit space, matching the other streams."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).unsqueeze(1).to(device)
        z = 0.5 * (model(xb) + model(torch.flip(xb, dims=[2])))
        out.append(z.cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DAT_DATA_DIR", "data"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--tag", default="slab")
    ap.add_argument("--axis", type=int, default=2, choices=(0, 1, 2),
                    help="Projection axis: 2 transversal, 1 coronal, 0 sagittal.")
    ap.add_argument("--slices", type=int, default=SLAB_SLICES)
    ap.add_argument("--size", type=int, default=SLAB_SIZE)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  torch {torch.__version__}")

    data_dir = Path(args.data_dir)
    rois = load_rois()
    cache = np.load(data_dir / "cache_train_reg.npy", mmap_mode="r")
    uids = pd.read_csv(data_dir / "cache_train.csv")["uid"]
    y = (
        pd.read_csv(data_dir / "train_labels_JNDlMjr.csv")
        .set_index("uid")["is_pathologic"]
        .reindex(uids)
        .to_numpy(dtype=np.float32)
    )
    geometry = pd.read_csv(data_dir / "geometry.csv").set_index("uid").reindex(uids).reset_index()
    centers = infer_center(geometry)

    print(f"Building {args.size}x{args.size} {PLANES[args.axis]} slabs "
          f"({args.slices} slices)...", flush=True)
    X = np.stack([
        make_slab(np.asarray(cache[i], dtype=np.float32), rois,
                  axis=args.axis, slices=args.slices, size=args.size)
        for i in range(cache.shape[0])
    ])
    print(f"  {X.nbytes / 1e6:.1f} MB, mean {X.mean():.3f}")

    folds = list(grouped_folds(pd.Series(y), centers))
    oof = np.zeros(len(y))
    start = time.time()
    for k, (train_idx, val_idx) in enumerate(folds, start=1):
        print(f"\n=== fold {k}/{len(folds)}  train={len(train_idx)} val={len(val_idx)} ===")
        logits = []
        for seed in range(args.seeds):
            model = train_one(X, y, train_idx, args.epochs, args.batch_size, args.lr, device, seed)
            logits.append(predict(model, X[val_idx], device))
            torch.save(
                {kk: v.cpu() for kk, v in model.state_dict().items()},
                data_dir / f"{args.tag}_fold{k}_seed{seed}.pt",
            )
        fold_logit = np.mean(logits, axis=0)
        oof[val_idx] = fold_logit
        from sklearn.metrics import log_loss, roc_auc_score

        p = 1.0 / (1.0 + np.exp(-fold_logit))
        if len(np.unique(y[val_idx])) > 1:
            print(
                f"  fold {k}: log_loss={log_loss(y[val_idx], np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]):.4f}"
                f"  auc={roc_auc_score(y[val_idx], p):.4f}"
            )

    prob = 1.0 / (1.0 + np.exp(-oof))
    print("\nSlab out-of-fold: " + "  ".join(f"{k}={v:.4f}" for k, v in report(y, np.clip(prob, 1e-6, 1 - 1e-6)).items()))
    pd.DataFrame({"uid": uids.values, "logit": oof, "prob": prob}).to_csv(
        data_dir / f"{args.tag}_oof.csv", index=False
    )
    print(f"Wrote {args.tag}_oof.csv  ({(time.time() - start) / 60:.1f} min)")

    print("\nRefitting on all data...")
    for seed in range(args.seeds):
        model = train_one(X, y, np.arange(len(y)), args.epochs, args.batch_size, args.lr, device, seed)
        torch.save(
            {kk: v.cpu() for kk, v in model.state_dict().items()},
            data_dir / f"{args.tag}_full_seed{seed}.pt",
        )
    print("Done.")


if __name__ == "__main__":
    main()
