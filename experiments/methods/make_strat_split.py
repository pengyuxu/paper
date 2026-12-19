#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the alternative class-stratified 80:20 split (Round-17 sensitivity analysis).

`work/<ver>/csv/train_set_2.csv` is a row-order 80:20 split: the first 7,428 rows
are the training list and the last 1,816 rows the validation list, with no
stratification.  Section 3.4.1 of the manuscript notes that this leaves some
classes poorly represented in the validation tail.  This script writes a
stratified alternative,

    work/<ver>/csv/train_set_2_strat_s42.csv

with exactly the same 7,428 / 1,816 sizes (so `paths.TRAIN_ROWS` is unchanged)
and the rows ordered train-first, val-last.  The row assignment is computed once
from the updated-version class ids (the finer 99-class grid) and then applied to
both versions by protein_id, so the two versions keep identical partitions.  The
assignment depends only on the class multiset and a fixed seed.

Rare-class handling: a class contributes at most n-2 rows to validation, so a
2-member class stays entirely in training where the rare-class synthesis step
needs it.  The residual needed to hit 1,816 exactly is absorbed by classes with
the largest counts.

The original split file is never modified.  Re-running with the same seed
reproduces the file byte for byte.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/experiments/", 1)[0])

from experiments.common import paths  # noqa: E402

SEED = 42
VERS = ("paper", "updated")
N_TRAIN = paths.TRAIN_ROWS                     # 7,428
N_VAL = 9244 - N_TRAIN                         # 1,816


def assign_val(y, n_val):
    """Return a boolean mask of validation rows, stratified by class."""
    y = np.asarray(y)
    rng = np.random.default_rng(SEED)
    val = np.zeros(len(y), dtype=bool)
    # per-class validation quota
    quota = {}
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        n = len(idx)
        q = int(round(0.2 * n))
        q = min(q, max(0, n - 2))
        quota[int(c)] = q
    # absorb the residual on the largest classes (never below the n-2 cap)
    total = sum(quota.values())
    order = sorted(np.unique(y), key=lambda c: -(y == c).sum())
    i = 0
    while total != n_val:
        c = int(order[i % len(order)])
        n = int((y == c).sum())
        step = 1 if total < n_val else -1
        if 0 <= quota[c] + step <= max(0, n - 2):
            quota[c] += step
            total += step
        i += 1
    for c, q in quota.items():
        if q:
            idx = np.flatnonzero(y == c)
            val[rng.choice(idx, size=q, replace=False)] = True
    return val


def main():
    ref = pd.read_csv(paths.csv_dir("updated") / "train_set_2.csv")
    mask = assign_val(ref["class_id"].values, N_VAL)
    assert mask.sum() == N_VAL, mask.sum()
    assert (~mask).sum() == N_TRAIN
    # order: all training rows first (original relative order), then val rows
    order = np.concatenate([np.flatnonzero(~mask), np.flatnonzero(mask)])
    ids = ref["protein_id"].values[order]
    print("val rows %d (%.1f%%), train rows %d"
          % (mask.sum(), 100 * mask.sum() / len(mask), (~mask).sum()))
    print("classes in val %d / %d" % (len(set(ref["class_id"].values[mask])),
                                      ref["class_id"].nunique()))
    for ver in VERS:
        d = pd.read_csv(paths.csv_dir(ver) / "train_set_2.csv")
        m = dict(zip(d["protein_id"], d["class_id"]))
        out = pd.DataFrame({"protein_id": ids,
                            "class_id": [m[i] for i in ids]})
        dest = paths.csv_dir(ver) / "train_set_2_strat_s42.csv"
        out.to_csv(dest, index=False)
        print("wrote", dest, out.shape)


if __name__ == "__main__":
    main()
