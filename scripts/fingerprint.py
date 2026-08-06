"""Group scans by acquisition setup, for honest grouped cross-validation.

The competition says the scans come from ten hospitals but ships no center
column, so grouped CV needs a proxy. The first proxy was in-plane spacing
rounded to two decimals, which is wrong in both directions:

  - it SPLITS one scanner across many groups. About 190 scans share
    shape_x=128, zoom_x=3.90, fov_x=498.61 -- plainly one setup -- but land in
    seven different groups because shape_z runs 36..44. shape_z is the number
    of slices acquired, which varies per patient, not per scanner.
  - it MERGES unrelated scans. Every group with fewer than 20 members was
    bucketed into a single "-1.0" catch-all: 89 scans spanning 35 distinct
    spacings and at least two unrelated acquisition families.

Both directions corrupt grouped CV in the same way: a site that appears in more
than one group can be trained on and validated against simultaneously, so the
estimate is optimistic exactly where it claims to be conservative. That matters
here, because CV has been over-predicting the leaderboard by a widening margin
(+0.025 on the first submission, +0.068 on the second).

The fingerprint used instead is the in-plane reconstruction geometry: matrix
size (shape_x, shape_y) together with in-plane voxel size, which is fixed by
the scanner and its reconstruction protocol. Within a matrix size, spacings are
clustered by proximity rather than rounded, because some sites vary zoom
slightly per scan (1.41..1.47 is one setup, not seven).

Deliberately does NOT use shape_z, fov_z, or anything patient-dependent.

Usage:
    python scripts/fingerprint.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("DAT_DATA_DIR", "data"))

# Two scans belong to the same setup if their in-plane spacing differs by less
# than this.
#
# Bounded from above by a real pair: within the 128x128 block, 207 scans sit at
# exactly 2.3000 and 149 at exactly 2.3976. Exact values repeated hundreds of
# times are fixed reconstruction protocols, so those are two different setups
# -- but they are only 0.0976mm apart, and a 0.10 tolerance chained them into a
# single 360-scan group.
#
# Bounded from below by the jitter within one site: the same block contains a
# continuous spread from 1.37 to 1.88 in steps of roughly 0.007-0.04, counts of
# one to five each, which is one scanner with operator-set zoom rather than
# fifty scanners.
#
# 0.05 separates the exact-valued protocols while still merging the jittered
# family, and single linkage is appropriate precisely because that family is a
# chain.
SPACING_TOL = 0.05


def fingerprint(geometry: pd.DataFrame, tol: float = SPACING_TOL) -> pd.Series:
    """Label each scan with its acquisition-setup group.

    Single-linkage clustering on in-plane spacing alone: sort the spacings and
    start a new group wherever consecutive values differ by more than `tol`.
    Single linkage specifically, because one site's jitter forms a chain of
    small steps that any compact-cluster method would break apart.

    Matrix size is deliberately NOT part of the key, even though it looks like
    an obvious scanner property. 530 scans sit at exactly 2.46mm spread across
    25 different matrix sizes from 118 to 256 -- one scanner reconstructing a
    variable field of view, not 25 scanners. Keying on matrix shatters it.

    The two possible errors are not symmetric, which decides the design:

      - splitting one site across groups lets grouped CV train on part of a
        site and validate on the rest, so the estimate is optimistic exactly
        where it claims to be conservative;
      - merging two sites that share a spacing only makes the estimate
        pessimistic.

    Optimism is what has been hurting us -- CV over-predicted the leaderboard
    by 0.025 then 0.068 -- so where the evidence is ambiguous this errs toward
    merging.
    """
    order = geometry["zoom_x"].sort_values()
    breaks = (order.diff() > tol).cumsum()
    labels = pd.Series(index=geometry.index, dtype=object)
    for _, idx in order.groupby(breaks).groups.items():
        labels.loc[idx] = f"{geometry.loc[idx, 'zoom_x'].mean():.2f}mm"
    return labels


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from dat.validation import infer_center

    geometry = pd.read_csv(DATA_DIR / "geometry.csv")
    labels = pd.read_csv(DATA_DIR / "train_labels_JNDlMjr.csv")
    df = geometry.merge(labels, on="uid")

    df["old"] = infer_center(df)
    df["new"] = fingerprint(df)

    print(f"old fingerprint: {df.old.nunique()} groups")
    print(f"new fingerprint: {df.new.nunique()} groups\n")

    summary = (
        df.groupby("new")
        .agg(n=("uid", "size"), pos=("is_pathologic", "mean"), old_groups=("old", "nunique"))
        .sort_values("n", ascending=False)
    )
    print(summary.round(3).to_string())

    # The diagnostic that matters: a setup spread across several old groups was
    # being trained on and validated against at the same time.
    split = summary[summary.old_groups > 1]
    if len(split):
        print(f"\n{len(split)} setup(s) were split across multiple old groups:")
        print(split.to_string())
        n_leaked = int(split.n.sum())
        print(f"  {n_leaked} scans ({n_leaked / len(df):.1%}) could leak across folds under the old scheme.")

    tiny = summary[summary.n < 20]
    print(f"\n{len(tiny)} group(s) with <20 scans, {int(tiny.n.sum())} scans total.")
    print("These stay as their own groups: merging unrelated setups into one")
    print("bucket is what produced the -1.0 problem in the first place.")


if __name__ == "__main__":
    main()
