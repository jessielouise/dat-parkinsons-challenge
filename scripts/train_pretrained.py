"""Fine-tune a MedicalNet-pretrained 3D ResNet under the same grouped folds.

Same fold partition as every other stream, so the out-of-fold predictions stay
blendable with the classical model, the from-scratch CNN and the slab.

Uses the coarse 2mm/96^3 registered cache rather than the fine striatal grid:
MedicalNet was pretrained on whole-organ volumes, so a full-head field of view
is closer to what its filters expect than a 96mm crop would be.

Usage:
    python scripts/train_pretrained.py
    python scripts/train_pretrained.py --arch resnet18 --epochs 30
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

from dat.cnn import augment  # noqa: E402
from dat.pretrained import MedNet, save_weights  # noqa: E402
from dat.validation import grouped_folds, infer_center, report  # noqa: E402


def train_one(X, y, train_idx, args, device, seed):
    torch.manual_seed(seed)
    model = MedNet(arch=args.arch, pretrained=True, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.param_groups(args.lr), weight_decay=1e-4)
    steps = max(1, len(train_idx) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[g["lr"] for g in opt.param_groups],
        total_steps=args.epochs * steps,
        pct_start=0.25,
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    yt = torch.from_numpy(y).to(device)
    # Mixed precision: 14M parameters at 96^3 is tight on 8GB, and this is the
    # difference between batch 4 and batch 8.
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    model.train()
    for epoch in range(args.epochs):
        order = rng.permutation(train_idx)
        total = 0.0
        for s in range(steps):
            idx = np.sort(order[s * args.batch_size : (s + 1) * args.batch_size])
            if len(idx) == 0:
                continue
            xb = torch.from_numpy(X[idx].astype(np.float32)).unsqueeze(1).to(device)
            xb = augment(xb, generator=gen, blur=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                loss = loss_fn(model(xb), yt[torch.from_numpy(idx).to(device)])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.detach().item()
        if (epoch + 1) % 5 == 0:
            print(f"    epoch {epoch + 1}/{args.epochs}  loss={total / steps:.4f}", flush=True)
    return model


@torch.no_grad()
def predict(model, X, device, batch_size=8):
    """Mirror-averaged in logit space, matching every other stream."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size].astype(np.float32)).unsqueeze(1).to(device)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            z = 0.5 * (model(xb) + model(torch.flip(xb, dims=[2])))
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DAT_DATA_DIR", "data"))
    ap.add_argument("--arch", default="resnet10", choices=("resnet10", "resnet18", "resnet34"))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=8)
    # An order of magnitude below the from-scratch net's 3e-4: the backbone
    # starts useful, so the risk is destroying it rather than underfitting.
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--tag", default="mednet")
    ap.add_argument("--cache", default="cache_train_reg.npy")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  torch {torch.__version__}  arch={args.arch}")

    data_dir = Path(args.data_dir)
    X = np.load(data_dir / args.cache, mmap_mode="r")
    uids = pd.read_csv(data_dir / "cache_train.csv")["uid"]
    y = (
        pd.read_csv(data_dir / "train_labels_JNDlMjr.csv")
        .set_index("uid")["is_pathologic"]
        .reindex(uids)
        .to_numpy(dtype=np.float32)
    )
    geometry = pd.read_csv(data_dir / "geometry.csv").set_index("uid").reindex(uids).reset_index()
    centers = infer_center(geometry)

    print("Loading volumes into RAM as float16...", flush=True)
    Xr = np.empty(X.shape, dtype=np.float16)
    for i in range(0, X.shape[0], 100):
        Xr[i : i + 100] = np.asarray(X[i : i + 100], dtype=np.float16)
    print(f"  {Xr.nbytes / 1e9:.2f} GB resident")

    folds = list(grouped_folds(pd.Series(y), centers))
    oof = np.zeros(len(y))
    start = time.time()
    for k, (train_idx, val_idx) in enumerate(folds, start=1):
        print(f"\n=== fold {k}/{len(folds)}  train={len(train_idx)} val={len(val_idx)} ===")
        logits = []
        for seed in range(args.seeds):
            model = train_one(Xr, y, train_idx, args, device, seed)
            logits.append(predict(model, Xr[val_idx], device))
            save_weights(model, data_dir / f"{args.tag}_fold{k}_seed{seed}.pt")
        fold_logit = np.mean(logits, axis=0)
        oof[val_idx] = fold_logit
        from sklearn.metrics import log_loss, roc_auc_score

        p = 1.0 / (1.0 + np.exp(-fold_logit))
        if len(np.unique(y[val_idx])) > 1:
            print(
                f"  fold {k}: log_loss={log_loss(y[val_idx], np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]):.4f}"
                f"  auc={roc_auc_score(y[val_idx], p):.4f}",
                flush=True,
            )

    prob = 1.0 / (1.0 + np.exp(-oof))
    print("\nMedNet out-of-fold: " + "  ".join(
        f"{k}={v:.4f}" for k, v in report(y, np.clip(prob, 1e-6, 1 - 1e-6)).items()
    ))
    pd.DataFrame({"uid": uids.values, "logit": oof, "prob": prob}).to_csv(
        data_dir / f"{args.tag}_oof.csv", index=False
    )
    print(f"Wrote {args.tag}_oof.csv  ({(time.time() - start) / 60:.1f} min)")

    print("\nRefitting on all data...")
    for seed in range(args.seeds):
        model = train_one(Xr, y, np.arange(len(y)), args, device, seed)
        save_weights(model, data_dir / f"{args.tag}_full_seed{seed}.pt")
    print("Done.")


if __name__ == "__main__":
    main()
