#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the PDB-entry-disjoint 80:20 split (Round-19 response to M4).

`work/<ver>/csv/train_set_2.csv` is a row-order split; `train_set_2_strat_s42.csv`
is class-stratified but still row-level, so a validation row can share its PDB
entry with a training row (Section 3.4.1 reports ~65% such rows). This script
builds

    work/<ver>/csv/train_set_2_entry_s42.csv

in which **no PDB entry appears on both sides**: the entry id is the prefix of
`protein_id` before the first underscore ("8ugd_8:R:3U_model1" -> "8ugd").
Sizes are held at 7,428 / 1,816 so `paths.TRAIN_ROWS` is unchanged and the run is
comparable with the released and stratified runs.

Assignment: classes receive a 20% validation quota (capped at n-2 so every class
keeps at least two training rows); whole entries are then assigned to validation
whenever their class counts stay inside the quotas, largest entries first, with a
subset-sum fill on the remaining deficit. The partition is deterministic (seed 42)
and is computed once on the updated 99-class grid, then applied to both versions
by `protein_id`, so the two versions keep identical entries on each side.

Usage:
  python -m experiments.methods.make_entry_split
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/experiments/", 1)[0])

from experiments.common import paths  # noqa: E402

SEED = 42
VERS = ("paper", "updated")
N_TRAIN = paths.TRAIN_ROWS
N_VAL = 9244 - N_TRAIN


def subset_hit(sizes, target):
    """Return indices of `sizes` summing to `target` (exact), or None."""
    reach = {0: []}
    for i, s in enumerate(sizes):
        new = {}
        for tot, chosen in reach.items():
            if tot + s <= target and tot + s not in reach:
                new[tot + s] = chosen + [i]
        reach.update(new)
        if target in reach:
            return reach[target]
    return reach.get(target)


def main():
    ref = pd.read_csv(paths.csv_dir("updated") / "train_set_2.csv")
    y = ref["class_id"].values
    entry = ref["protein_id"].str.split("_").str[0].values
    entries = pd.Series(entry).unique()
    rng = np.random.default_rng(SEED)

    quota = {}
    for c in np.unique(y):
        n = int((y == c).sum())
        quota[int(c)] = min(int(round(0.2 * n)), max(0, n - 2))

    in_val = np.zeros(len(y), dtype=bool)
    counts = {c: 0 for c in quota}
    sizes = {e: int((entry == e).sum()) for e in entries}
    order = list(rng.permutation(entries))
    order.sort(key=lambda e: -sizes[e])          # large entries first

    def entry_counts(e):
        return pd.Series(y[entry == e]).value_counts().to_dict()

    ecache = {e: entry_counts(e) for e in entries}

    used = 0
    for e in order:
        if used + sizes[e] > N_VAL:
            continue
        cts = ecache[e]
        if all(counts[c] + k <= quota[c] for c, k in cts.items()):
            in_val |= (entry == e)
            used += sizes[e]
            for c, k in cts.items():
                counts[c] += k

    # fill the residual with whole entries, smallest first (quotas relaxed)
    rest = [e for e in entries if not (in_val & (entry == e)).any()]
    rest.sort(key=lambda e: sizes[e])
    deficit = N_VAL - used
    if deficit:
        hit = subset_hit([sizes[e] for e in rest if sizes[e] <= N_VAL - used], deficit)
        if hit is not None:
            cand = [e for e in rest if sizes[e] <= N_VAL - used]
            for i in hit:
                in_val |= (entry == cand[i])
        else:
            for e in rest:
                if used + sizes[e] <= N_VAL:
                    in_val |= (entry == e)
                    used += sizes[e]
                    if used == N_VAL:
                        break

    assert in_val.sum() == N_VAL, int(in_val.sum())
    assert (~in_val).sum() == N_TRAIN
    assert not set(entry[in_val]) & set(entry[~in_val]), "entry leakage"
    assert set(np.unique(y[~in_val])) == set(np.unique(y)), "class lost from train"

    big = pd.Series(y).value_counts().index[0]
    print("val rows %d, train rows %d" % (in_val.sum(), (~in_val).sum()))
    print("val entries %d, train entries %d"
          % (len(set(entry[in_val])), len(set(entry[~in_val]))))
    print("entry overlap %d" % len(set(entry[in_val]) & set(entry[~in_val])))
    print("classes in val %d / train %d / total %d"
          % (len(set(y[in_val])), len(set(y[~in_val])), ref["class_id"].nunique()))
    print("largest family: %d val rows / %d total"
          % (int((y[in_val] == big).sum()), int((y == big).sum())))

    idx_val = np.flatnonzero(in_val)
    idx_train = np.flatnonzero(~in_val)
    ids = np.concatenate([ref["protein_id"].values[idx_train],
                          ref["protein_id"].values[idx_val]])
    for ver in VERS:
        d = pd.read_csv(paths.csv_dir(ver) / "train_set_2.csv")
        m = dict(zip(d["protein_id"], d["class_id"]))
        out = pd.DataFrame({"protein_id": ids,
                            "class_id": [m[i] for i in ids]})
        dest = paths.csv_dir(ver) / "train_set_2_entry_s42.csv"
        out.to_csv(dest, index=False)
        print("wrote", dest, out.shape)


if __name__ == "__main__":
    main()
