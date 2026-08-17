"""Package submission/ plus the src/dat library and trained weights into a zip.

Run this to produce submission.zip for upload. Keeping it a script (rather than
zipping by hand) means the bundle is reproducible and you cannot forget to
include the library code that main.py imports.

Usage:
    python scripts/build_submission.py
    python scripts/build_submission.py --out submission_foldens.zip

`--out` exists so a variant can be built without destroying the zip that is
currently queued for upload. The default overwrites submission.zip, which is
what you want for the shipped bundle and emphatically not what you want while
an experiment is in flight.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "submission.zip"

# The runtime unzips this and runs main.py from the archive root, so main.py
# must sit at the top level with its imports resolvable beside it.
INCLUDE = [
    (REPO / "submission" / "main.py", "main.py"),
]

# Vendor the library in next to main.py.
LIB_SRC = REPO / "src" / "dat"
ASSETS_SRC = REPO / "submission" / "assets"

SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints"}

# The pickle stays out of the bundle. It is the training-side artifact; the
# runtime loads assets/model.json, which is version-independent. Shipping both
# means a future edit could load the pickle in the container by accident, which
# is exactly the fragility the JSON export exists to remove -- and it would
# fail there, not here.
SKIP_SUFFIXES = {".joblib", ".pkl"}

# Training-side modules that depend on packages the container does not have.
# pretrained2d needs timm, which is installed locally and not in the runtime.
# Nothing at inference imports it and its `import timm` is inside a function, so
# bundling it is harmless today -- but it is a module that cannot import its own
# dependency, sitting one careless import away from taking down a run.
SKIP_NAMES = {"pretrained2d.py"}


def _add_tree(zf: zipfile.ZipFile, src: Path, prefix: str) -> int:
    count = 0
    if not src.exists():
        return count
    for path in sorted(src.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix in SKIP_SUFFIXES or path.name in SKIP_NAMES:
            continue
        zf.write(path, f"{prefix}/{path.relative_to(src).as_posix()}")
        count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="Zip to write. Defaults to submission.zip.")
    ap.add_argument("--assets", default=str(ASSETS_SRC),
                    help="Asset directory to bundle. Lets a variant keep its own weights.")
    args = ap.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    assets = Path(args.assets)
    if not assets.is_absolute():
        assets = REPO / assets

    if out.exists():
        out.unlink()

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in INCLUDE:
            if not src.exists():
                raise FileNotFoundError(f"Required file missing: {src}")
            zf.write(src, arcname)

        n_lib = _add_tree(zf, LIB_SRC, "dat")
        n_assets = _add_tree(zf, assets, "assets")

    size_mb = out.stat().st_size / 1e6
    print(f"Wrote {out} ({size_mb:.1f} MB)")
    print(f"  library files: {n_lib}")
    print(f"  asset files:   {n_assets}")
    if n_assets == 0:
        print("  WARNING: no trained weights bundled, this will run as a constant baseline.")


if __name__ == "__main__":
    main()
