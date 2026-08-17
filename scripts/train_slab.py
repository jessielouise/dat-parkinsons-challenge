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

from dat.cnn import NATIVE_SPACINGS  # noqa: E402
from dat.features import load_rois  # noqa: E402
from dat.polar import augment_polar, make_polar  # noqa: E402
from dat.slab import (  # noqa: E402
    PLANES,
    SLAB_SIZE,
    SLAB_SLICES,
    SlabNet,
    augment2d,
    make_slab,
    tta_logits,
)
from dat.validation import grouped_folds, infer_center, report  # noqa: E402


def build_levels(cache, rois, args, device):
    """Slabs at each simulated native spacing.

    The resampling has to happen in 3D, before the projection, so this cannot
    be an on-the-fly 2D augmentation the way blur is for the 3D nets: a coarse
    acquisition loses information across slices, and projecting first would
    hide that. Each level is ~28MB, so holding all of them costs less than a
    fifth of a gigabyte.

    Level 0 is always the native volume, and is the only one used for
    validation and for the final predictions.
    """
    base = args.base
    spacings = (base,) + tuple(s for s in NATIVE_SPACINGS if s > base) if args.multires else (base,)
    # Which projection planes become channels. Coronal on its own tied as a
    # separate stream and was dropped, but a transversal slab projects the z
    # axis away entirely and coronal is precisely the view that carries it. As
    # a second channel it stops competing with the strongest model and starts
    # informing it -- the same shape as the morphology features, which paid off
    # by giving an existing model a measurement it lacked.
    #
    # Both planes put x (left-right) on the first image axis, so the existing
    # horizontal flip mirrors every channel correctly with no special casing.
    axes = [2, 1] if args.channels == "trans_cor" else [args.axis]
    levels = []
    for sp in spacings:
        rows = []
        for start in range(0, cache.shape[0], 64):
            block = np.asarray(cache[start : start + 64], dtype=np.float32)
            if sp > base:
                t = torch.from_numpy(block).unsqueeze(1).to(device)
                factor = base / sp
                coarse = torch.nn.functional.interpolate(
                    t, scale_factor=factor, mode="trilinear", align_corners=False
                )
                t = torch.nn.functional.interpolate(
                    coarse, size=t.shape[2:], mode="trilinear", align_corners=False
                )
                block = t.squeeze(1).cpu().numpy()
            ctr = None if base == 2.0 else tuple(d // 2 for d in cache.shape[1:])
            for vol in block:
                planes = [
                    make_slab(vol, rois, axis=a, slices=args.slices, size=args.size,
                              centre=ctr, projection=args.projection)
                    for a in axes
                ]
                rows.append(planes[0] if len(planes) == 1 else np.stack(planes))
        levels.append(np.stack(rows))
        print(f"  level spacing {sp}mm built ({len(axes)} channel(s))", flush=True)
    return levels, spacings


def make_model(X, arch, backbone=None, device="cuda"):
    """SlabNet by default; a pretrained 2D backbone when one is named.

    Kept behind a flag so the shipped path is byte-identical when --backbone is
    absent -- the slab carries 0.60 of the blend and is not worth destabilising
    for an experiment.
    """
    in_ch = X.shape[1] if X.ndim == 4 else 1
    if backbone is None:
        return SlabNet(in_channels=in_ch, **(arch or {})).to(device)
    from dat.pretrained2d import Backbone2D

    return Backbone2D(in_channels=in_ch, **backbone).to(device)


def train_one(X, y, train_idx, epochs, batch_size, lr, device, seed, levels=None, polar=False,
              arch=None, smoothing=0.0, backbone=None):
    torch.manual_seed(seed)
    model = make_model(X, arch, backbone, device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, len(train_idx) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.25)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    # Label smoothing pulls both targets toward 0.5 by eps/2, which caps how
    # confident gradient descent can ask the logits to become. Applied to the
    # targets rather than to the outputs on purpose: a clip clamps a prediction
    # after the model has already committed to it, whereas this changes what the
    # model is trained to want. The floor it induces is eps/2, so eps=0.05 stops
    # the model asking for anything past 0.975.
    yt = torch.from_numpy(y * (1.0 - smoothing) + 0.5 * smoothing).to(device)

    model.train()
    for epoch in range(epochs):
        order = rng.permutation(train_idx)
        total = 0.0
        for s in range(steps):
            idx = np.sort(order[s * batch_size : (s + 1) * batch_size])
            if len(idx) == 0:
                continue
            if levels is not None and len(levels) > 1:
                # A different simulated scanner per sample, so a batch spans
                # the acquisition range rather than one point in it.
                pick = rng.integers(len(levels), size=len(idx))
                batch_np = np.stack([levels[p][i] for p, i in zip(pick, idx)])
            else:
                batch_np = X[idx]
            xb = torch.from_numpy(batch_np).to(device)
            xb = xb if xb.ndim == 4 else xb.unsqueeze(1)
            xb = augment_polar(xb, generator=gen) if polar else augment2d(xb, generator=gen)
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
def predict(model, X, device, batch_size=64, polar=False, tta="mirror"):
    """Mirror-averaged in logit space, matching the other streams.

    `tta="geom"` adds small rotations and shifts around the observed scan. The
    polar parameterisation keeps its own mirror, since a horizontal flip is not
    the mirror once the hemispheres are unwrapped into (radius, angle).
    """
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device)
        xb = xb if xb.ndim == 4 else xb.unsqueeze(1)
        if polar:
            mir = xb.flip(dims=[3]).roll(1, dims=3).flip(dims=[1])
            z = 0.5 * (model(xb) + model(mir))
        else:
            z = tta_logits(model, xb, mode=tta)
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
    ap.add_argument("--widths", default="16,32,64",
                    help="Channels per stage. Capacity was held low because 1362 volumes "
                         "overfit, but that predates the robustness instruments.")
    ap.add_argument("--blocks", default="1,1,2", help="Residual blocks per stage.")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--cache", default="cache_train_reg.npy")
    # Base spacing of that cache. The slab has always projected the 2mm volume;
    # the 1.5mm striatal cache already exists for the 3D CNN and gives the
    # strongest stream ~1.3x the in-plane detail for nothing. Untried only
    # because the slab predates the fine cache mattering.
    ap.add_argument("--base", type=float, default=2.0)
    ap.add_argument("--channels", choices=("trans", "trans_cor"), default="trans",
                    help="trans_cor stacks the coronal projection as a second channel, "
                         "giving the model the z-extent a transversal slab projects away.")
    ap.add_argument("--polar", action="store_true",
                    help="Unwrap each hemisphere into (radius, angle) instead of a Cartesian crop.")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="Pull the training targets toward 0.5 by eps/2. Damps overconfidence "
                         "during training rather than clamping it afterwards.")
    ap.add_argument("--tta", choices=("none", "mirror", "geom"), default="mirror",
                    help="Test-time views to average over. geom adds small rotations and shifts.")
    ap.add_argument("--projection", default="max", choices=("max", "mean"),
                    help="How the slices collapse. max keeps the striatal peak; mean "
                         "integrates the whole column, which is a genuinely different "
                         "measurement rather than a re-parameterisation of the same one.")
    ap.add_argument("--backbone", default=None,
                    help="timm model name, e.g. resnet18. Replaces SlabNet with an "
                         "ImageNet-pretrained 2D backbone over the same slab.")
    ap.add_argument("--img-size", type=int, default=224,
                    help="Resize the slab before the backbone. ImageNet features are learned "
                         "at ~224px and 72px puts the striatum at a scale they never saw.")
    ap.add_argument("--freeze-stages", type=int, default=0,
                    help="Freeze this many leading stages, BatchNorm included. 11M parameters "
                         "against 1362 images will otherwise overwrite the transferred features.")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="Same architecture, random init -- the control that separates "
                         "'pretraining helped' from 'a bigger model helped'.")
    ap.add_argument("--multires", action="store_true",
                    help="Train on slabs resampled through several native spacings.")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    arch = {
        "widths": tuple(int(w) for w in args.widths.split(",")),
        "blocks": tuple(int(b) for b in args.blocks.split(",")),
        "dropout": args.dropout,
    }
    if len(arch["widths"]) != len(arch["blocks"]):
        raise SystemExit("--widths and --blocks must have the same number of stages")
    backbone = None
    if args.backbone:
        backbone = {
            "name": args.backbone,
            "pretrained": not args.no_pretrained,
            "img_size": args.img_size,
            "dropout": args.dropout,
            "freeze_stages": args.freeze_stages,
        }
        backbone["drop_rate"] = backbone.pop("dropout")

    n_par = sum(p.numel() for p in SlabNet(**arch).parameters())
    print(f"device: {device}  torch {torch.__version__}")
    print(f"arch widths={arch['widths']} blocks={arch['blocks']} dropout={args.dropout} "
          f"-> {n_par:,} params")

    data_dir = Path(args.data_dir)
    rois = load_rois()
    cache = np.load(data_dir / args.cache, mmap_mode="r")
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
          f"({args.slices} slices, multires={args.multires})...", flush=True)
    if args.polar:
        levels = [np.stack([make_polar(np.asarray(cache[i], dtype=np.float32), rois)
                            for i in range(cache.shape[0])])]
        spacings = ("polar",)
    else:
        levels, spacings = build_levels(cache, rois, args, device)
    X = levels[0]
    print(f"  {len(levels)} level(s) {spacings}, {sum(l.nbytes for l in levels) / 1e6:.1f} MB total")

    folds = list(grouped_folds(pd.Series(y), centers))
    oof = np.zeros(len(y))
    start = time.time()
    for k, (train_idx, val_idx) in enumerate(folds, start=1):
        print(f"\n=== fold {k}/{len(folds)}  train={len(train_idx)} val={len(val_idx)} ===")
        logits = []
        for seed in range(args.seeds):
            model = train_one(X, y, train_idx, args.epochs, args.batch_size, args.lr, device, seed,
                              levels, args.polar, arch, args.label_smoothing, backbone)
            logits.append(predict(model, X[val_idx], device, polar=args.polar, tta=args.tta))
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
        model = train_one(X, y, np.arange(len(y)), args.epochs, args.batch_size, args.lr, device, seed,
                          levels, args.polar, arch, args.label_smoothing, backbone)
        torch.save(
            {kk: v.cpu() for kk, v in model.state_dict().items()},
            data_dir / f"{args.tag}_full_seed{seed}.pt",
        )
    print("Done.")


if __name__ == "__main__":
    main()
