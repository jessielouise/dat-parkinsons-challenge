"""Feed the inference pipeline scans unlike our seven centers and see what breaks.

The board says our discrimination does not survive the trip: auc 0.9638
cross-validated against 0.9542 on the test centers, and that gap has been
exactly 0.0096 across two structurally different submissions. Population
difficulty does not reproduce to four decimal places. A deterministic
preprocessing failure would -- the same scans fail every run, each one scored at
the prior, each one costing ~0.70 log loss against a typical ~0.27, and all of
them receiving an identical probability, which depresses auc through ties as
well.

Every scan we have ever run through this pipeline came from the same seven
scanners the pipeline was built around, so nothing has ever tested it against
the things a genuinely unfamiliar centre would send: a different data type, a
4D reconstruction with a trailing volume axis, an oblique acquisition, a matrix
we have never seen, intensities in different units.

**Two failure modes, and the quiet one is worse.** A perturbation that throws is
now survivable -- predict_one degrades to the classical answer, and only a
classical-path failure reaches the constant. A perturbation that returns a
confidently *different* answer is the dangerous one, because nothing reports it
and the scan is scored as though the pipeline had understood it. So this
measures both: which tier each input lands in, and how far the prediction moved.

Usage:
    python scripts/fuzz_pipeline.py
    python scripts/fuzz_pipeline.py --n 5
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))
# Off C: deliberately -- that drive has been filled by scratch files before.
TMP = Path(os.environ.get("DAT_FUZZ_TMP", DATA_DIR.parent / "fuzz-temp"))


def load_main():
    """Import submission/main.py as a module without packaging it."""
    spec = importlib.util.spec_from_file_location("subm", REPO / "submission" / "main.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["subm"] = m
    spec.loader.exec_module(m)
    m.NIFTI_DIR = DATA_DIR / "niftis"
    m.ASSETS_DIR = REPO / "submission" / "assets"
    return m


# Each mutation takes a nibabel image and returns a new one. They are meant to
# be *plausible*, not adversarial: every one is something a real site could
# genuinely send.
def _img(data, affine, header=None):
    return nib.Nifti1Image(np.asarray(data), affine, header)


MUTATIONS = {
    "baseline": lambda im: im,
    # Storage format. Reconstructions arrive as counts in integer types at
    # least as often as they arrive as floats.
    "int16": lambda im: _img(np.asarray(im.dataobj).astype(np.int16), im.affine),
    "uint16": lambda im: _img(np.clip(np.asarray(im.dataobj), 0, None).astype(np.uint16), im.affine),
    "float64": lambda im: _img(np.asarray(im.dataobj).astype(np.float64), im.affine),
    # Units. Our normalisation is a 99.5th-percentile divide, so a global scale
    # should be harmless -- worth confirming rather than assuming.
    "scale_x1000": lambda im: _img(np.asarray(im.dataobj) * 1000.0, im.affine),
    "scale_x0.001": lambda im: _img(np.asarray(im.dataobj) * 0.001, im.affine),
    "negative_offset": lambda im: _img(np.asarray(im.dataobj) - 50.0, im.affine),
    # A trailing singleton volume axis is extremely common in SPECT/PET
    # reconstructions and is the single most likely shape surprise.
    "4d_trailing": lambda im: _img(np.asarray(im.dataobj)[..., None], im.affine),
    # Geometry.
    "flip_x": lambda im: _img(np.asarray(im.dataobj), np.diag([-1, 1, 1, 1]) @ im.affine),
    "oblique_15deg": lambda im: _img(np.asarray(im.dataobj), _rot(im.affine, 15.0)),
    "spacing_6mm": lambda im: _img(np.asarray(im.dataobj), _zoom(im.affine, 6.0 / 2.0)),
    "spacing_1mm": lambda im: _img(np.asarray(im.dataobj), _zoom(im.affine, 1.0 / 2.0)),
    "cropped_fov": lambda im: _img(np.asarray(im.dataobj)[10:-10, 10:-10, 10:-10], im.affine),
    # Degenerate content.
    "with_nan": lambda im: _img(_poison(im, np.nan), im.affine),
    "with_inf": lambda im: _img(_poison(im, np.inf), im.affine),
    "all_zero": lambda im: _img(np.zeros_like(np.asarray(im.dataobj)), im.affine),
}


def _rot(affine, deg):
    a = np.deg2rad(deg)
    r = np.eye(4)
    r[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return r @ affine


def _zoom(affine, factor):
    out = affine.copy()
    out[:3, :3] = out[:3, :3] * factor
    return out


def _poison(im, value):
    d = np.asarray(im.dataobj).astype(np.float32).copy()
    d[0, 0, 0] = value
    return d


def tier(m, model, path, ensemble, classical_only):
    """Which fallback tier this input landed in, and its prediction."""
    try:
        p = float(m.predict_one(model, path, ensemble))
    except Exception as exc:
        return "PRIOR (threw)", float(m.FALLBACK_PROB), type(exc).__name__
    if abs(p - m.FALLBACK_PROB) < 1e-12:
        return "PRIOR", p, ""
    if abs(p - classical_only) < 1e-9:
        return "classical", p, ""
    return "full", p, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="How many real scans to mutate.")
    args = ap.parse_args()

    m = load_main()
    model = m.load_model()
    ensemble = m.load_ensemble()
    uids = pd.read_csv(DATA_DIR / "cache_train.csv")["uid"][: args.n].tolist()

    TMP.mkdir(parents=True, exist_ok=True)
    print(f"scratch: {TMP}\n")
    rows = []
    for uid in uids:
        src = m.NIFTI_DIR / f"{uid}.nii.gz"
        base_img = nib.load(src)
        base_pred = float(m.predict_one(model, src, ensemble))
        cls_pred = float(m.predict_one(model, src, None))

        for name, fn in MUTATIONS.items():
            path = TMP / f"{uid}_{name}.nii.gz"
            try:
                nib.save(fn(base_img), path)
            except Exception as exc:
                rows.append((uid, name, "UNWRITABLE", np.nan, np.nan, type(exc).__name__))
                continue
            t, p, err = tier(m, model, path, ensemble, cls_pred)
            rows.append((uid, name, t, p, p - base_pred, err))
            path.unlink(missing_ok=True)

    df = pd.DataFrame(rows, columns=["uid", "mutation", "tier", "pred", "delta", "error"])

    print(f"{'mutation':18s} {'tier':16s} {'max |delta|':>11s}  {'worst error':<24s}")
    for name in MUTATIONS:
        sub = df[df.mutation == name]
        tiers = sorted(set(sub.tier))
        worst = sub.delta.abs().max()
        err = next((e for e in sub.error if e), "")
        flag = ""
        if any(t.startswith("PRIOR") for t in tiers):
            flag = "  <-- scored at the prior"
        elif worst > 0.05 and "full" in tiers:
            flag = "  <-- SILENT: full pipeline, different answer"
        print(f"{name:18s} {'/'.join(tiers):16s} {worst:11.4f}  {err:<24s}{flag}")

    print(f"\n{len(df)} runs over {args.n} scans.")
    bad = df[df.tier.str.startswith("PRIOR")]
    silent = df[(df.tier == "full") & (df.delta.abs() > 0.05)]
    print(f"  landed at the prior: {len(bad)}")
    print(f"  silently different:  {len(silent)}  (full pipeline, |delta| > 0.05)")
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
