"""Train the 3D CNN under the same grouped folds as the classical model.

Uses the identical fold partition, which is what makes the two models'
out-of-fold predictions blendable: every scan is scored by a CNN and by a
LightGBM/logistic blend that were both fit without ever seeing it. Blending
predictions from different fold structures would leak.

No early stopping on the validation fold. Stopping on the same split that is
later reported would tune the epoch count on the evaluation data and inflate
the out-of-fold estimate. A fixed budget with a cosine schedule is chosen once
and applied to every fold, so the reported number means what it says.

Writes:
    cnn_oof.csv          uid, logit, prob -- out-of-fold, for blending
    cnn_fold{k}.pt       per-fold weights
    cnn_full.pt          weights refit on all data, for the submission

Usage:
    python scripts/train_cnn.py
    python scripts/train_cnn.py --epochs 60 --seeds 3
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

from dat.cnn import DaTNet, augment, predict_logits, save_weights  # noqa: E402
from dat.validation import grouped_folds, infer_center, report  # noqa: E402


def load_data(data_dir: Path, cache: str = "cache_train_reg.npy"):
    X = np.load(data_dir / cache, mmap_mode="r")
    uids = pd.read_csv(data_dir / "cache_train.csv")["uid"]
    labels = pd.read_csv(data_dir / "train_labels_JNDlMjr.csv").set_index("uid")["is_pathologic"]
    geometry = pd.read_csv(data_dir / "geometry.csv").set_index("uid")

    y = labels.reindex(uids).to_numpy(dtype=np.float32)
    geo = geometry.reindex(uids).reset_index()
    centers = infer_center(geo)

    # Hold the stack in RAM as float16 (2.4GB instead of 4.8GB) and cast on the
    # GPU. Random-access reads from a memmap on an external drive would
    # otherwise dominate every epoch.
    print("Loading volumes into RAM as float16...", flush=True)
    Xr = np.empty(X.shape, dtype=np.float16)
    for i in range(0, X.shape[0], 100):
        Xr[i : i + 100] = np.asarray(X[i : i + 100], dtype=np.float16)
    print(f"  {Xr.nbytes / 1e9:.2f} GB resident")
    return Xr, y, uids, centers


def train_one(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    seed: int,
    model_kwargs: dict | None = None,
    strong_aug: bool = False,
    blur_aug: bool = False,
    resample_aug: bool = False,
) -> DaTNet:
    torch.manual_seed(seed)
    model = DaTNet(**(model_kwargs or {})).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, len(train_idx) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.25
    )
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
            xb = torch.from_numpy(X[idx].astype(np.float32)).unsqueeze(1).to(device)
            xb = augment(xb, generator=gen, strong=strong_aug, blur=blur_aug, resample=resample_aug)
            logits = model(xb)
            # Index the label tensor with a torch tensor, not the numpy array:
            # indexing a CUDA tensor with a numpy array forces a host round
            # trip on every step and is deprecated in newer torch.
            batch_y = yt[torch.from_numpy(idx).to(device)]
            loss = loss_fn(logits, batch_y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            # detach before converting: float() on a grad-tracking tensor keeps
            # the autograd graph alive across the epoch's accumulation and warns.
            total += loss.detach().item()
        if (epoch + 1) % 10 == 0:
            print(f"    epoch {epoch + 1}/{epochs}  loss={total / steps:.4f}", flush=True)
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DAT_DATA_DIR", "data"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seeds", type=int, default=1, help="Models averaged per fold.")
    ap.add_argument("--folds", type=int, default=5)
    # Input and architecture are selectable so that variants -- the fine
    # striatal cache, a wider net -- can be trained and blended without
    # overwriting each other's weights or out-of-fold predictions. Every run
    # keeps the same fold partition, so all their OOF files stay blendable.
    ap.add_argument("--cache", default="cache_train_reg.npy")
    ap.add_argument("--tag", default="cnn", help="Prefix for weights and OOF output.")
    ap.add_argument("--widths", default="16,32,64,128")
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--aug", choices=("basic", "strong", "blur", "resample", "blurres", "all"), default="basic")
    args = ap.parse_args()

    model_kwargs = {
        "widths": tuple(int(w) for w in args.widths.split(",")),
        "dropout": args.dropout,
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  torch {torch.__version__}")
    if device == "cpu":
        print("WARNING: no GPU visible, this will be extremely slow.")

    data_dir = Path(args.data_dir)
    X, y, uids, centers = load_data(data_dir, args.cache)
    print(f"{len(y)} scans, {y.mean():.1%} positive, {centers.nunique()} centers")
    print(f"cache={args.cache} shape={X.shape[1:]}  widths={model_kwargs['widths']}  aug={args.aug}  tag={args.tag}")

    oof = np.zeros(len(y), dtype=np.float64)
    folds = list(grouped_folds(pd.Series(y), centers, n_splits=args.folds))

    start = time.time()
    for k, (train_idx, val_idx) in enumerate(folds, start=1):
        print(f"\n=== fold {k}/{len(folds)}  train={len(train_idx)} val={len(val_idx)} ===")
        logits = []
        for seed in range(args.seeds):
            model = train_one(
                X, y, train_idx, args.epochs, args.batch_size, args.lr, device, seed,
                model_kwargs, args.aug in ("strong", "all"),
                args.aug in ("blur", "blurres", "all"), args.aug in ("resample", "blurres", "all"),
            )
            logits.append(predict_logits(model, X[val_idx], device))
            save_weights(model, data_dir / f"{args.tag}_fold{k}_seed{seed}.pt")
        fold_logit = np.mean(logits, axis=0)
        oof[val_idx] = fold_logit
        p = 1.0 / (1.0 + np.exp(-fold_logit))
        from sklearn.metrics import log_loss, roc_auc_score

        yv = y[val_idx]
        if len(np.unique(yv)) > 1:
            print(
                f"  fold {k}: log_loss={log_loss(yv, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]):.4f}"
                f"  auc={roc_auc_score(yv, p):.4f}"
            )

    prob = 1.0 / (1.0 + np.exp(-oof))
    scores = report(y, np.clip(prob, 1e-6, 1 - 1e-6))
    print("\nCNN out-of-fold: " + "  ".join(f"{k}={v:.4f}" for k, v in scores.items()))

    pd.DataFrame({"uid": uids.values, "logit": oof, "prob": prob}).to_csv(
        data_dir / f"{args.tag}_oof.csv", index=False
    )
    print(f"Wrote {data_dir / (args.tag + '_oof.csv')}  ({(time.time() - start) / 60:.1f} min)")

    print("\nRefitting on all data for the submission...")
    for seed in range(args.seeds):
        model = train_one(
            X, y, np.arange(len(y)), args.epochs, args.batch_size, args.lr, device, seed,
            model_kwargs, args.aug in ("strong", "all"),
                args.aug in ("blur", "blurres", "all"), args.aug in ("resample", "blurres", "all"),
        )
        save_weights(model, data_dir / f"{args.tag}_full_seed{seed}.pt")
    print("Done.")


if __name__ == "__main__":
    main()
