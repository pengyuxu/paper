#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-19 reviewer evidence: FPS effect on entry-disjoint scored rows.

Round-3 report, M4: the released validation split is a row-order split and
about 65% of its rows belong to a PDB entry that also occurs in training, so
the headline MC-FPS validation gain is measured on a partition that is not
entry-disjoint.  Two controls answer the question.  This script is the
scoring-level one, which needs no training and therefore also covers the
*test* split:

    restrict the scored rows to those whose PDB entry is absent from the
    training rows of the same partition, and recompute exactly the same
    statistics as Section 5.2.1 / Supplementary Table S11 from the released
    25-pass caches.

The retraining-level control (checkpoints fitted on an entry-disjoint
partition) is `review_round19_entry.py`; it needs the two retrained runs.

Entry key = the prefix of `protein_id` before the first colon
("8ugd_8:R:3U_model1" -> "8ugd_8"), the key used by Section 3.4.1 and
Supplementary Section S11 when they report 4,539 entries, 1,234 validation
entries and the 65% row overlap.  It is finer than the four-character PDB code
used by `make_entry_split.py`, so a partition that is disjoint on the PDB code
(the retraining control) is also disjoint on this key.

Inputs are npz caches only (CPU, seconds):
    experiments/results/<ver>/deep/<run>__<ckpt>__seeded42_K25_<split>.npz
    experiments/results/<ver>/deep/<run>__<ckpt>__first42_K1_<split>.npz

Output: experiments/results/review_round19_entryscore.json

Usage:
  python -m experiments.methods.review_round19_entryscore
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../..")

from experiments.methods.review_round17_prevalence import (  # noqa: E402
    aurc, load_probs, macro_f1, pairwise_disagreement)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "results"

NC = {"paper": 97, "updated": 99}
VERS = ("paper", "updated")
SPLITS = ("val", "test")
N_VAL = 1816                       # row-order split: last 1,816 of 9,244 rows
RUNS = [("v3", "v3_noSynth_s2", "best_model"),
        ("v5", "v5_s2", "swa_model")]


def entry(pid):
    return pid.split(":")[0]


def read_split():
    path = ROOT / "work" / "updated" / "csv" / "train_set_2.csv"
    with open(path) as f:
        rows = list(csv.DictReader(f))
    ids = [r["protein_id"] for r in rows]
    train_ids, val_ids = ids[:-N_VAL], ids[-N_VAL:]
    return ids, train_ids, val_ids


def d0_pred(ver, run, ckpt, split):
    p = RESULTS / ver / "deep" / ("%s__%s__first42_K1_%s.npz"
                                  % (run, ckpt, split))
    z = np.load(p)
    s = z["scores"].astype(np.float64)
    if s.ndim == 3:
        s = s[0]
    return s.argmax(1), z["labels"].astype(np.int64)


def score(p, y, nc, d0=None):
    preds = p.argmax(2)
    single = np.array([macro_f1(preds[k], y, nc) for k in range(preds.shape[0])])
    single_aurc = np.array([aurc(p[k], y) for k in range(preds.shape[0])])
    mix = p.mean(0)
    out = {
        "n": int(len(y)),
        "n_classes": int(len(np.unique(y))),
        "single_macro_f1_mean": float(single.mean()),
        "single_macro_f1_sd": float(single.std(ddof=1)),
        "k25_macro_f1": float(macro_f1(mix.argmax(1), y, nc)),
        "k25_minus_single_mean": float(macro_f1(mix.argmax(1), y, nc)
                                       - single.mean()),
        "pairwise_disagreement": pairwise_disagreement(preds),
        "single_aurc_mean": float(single_aurc.mean()),
        "k25_aurc": float(aurc(mix, y)),
    }
    if d0 is not None:
        pred, yy = d0
        out["d0"] = {"acc": float((pred == yy).mean()),
                     "macro_f1": macro_f1(pred, yy, nc)}
    return out


def main():
    all_ids, train_ids, val_ids = read_split()
    train_entries = {entry(pid) for pid in train_ids}
    out = {"version_all": "updated", "nc": NC, "train_rows": len(train_ids),
           "train_entries": len(train_entries), "val_rows": len(val_ids),
           "runs": {}, "split_overlap": {}}

    for ver in VERS:
        for split in SPLITS:
            d = np.load(RESULTS / ver / "deep"
                        / ("v3_noSynth_s2__best_model__seeded42_K25_%s.npz"
                           % split), allow_pickle=True)
            ids = [str(i) for i in d["ids"]]
            keep = np.array([entry(pid) not in train_entries for pid in ids])
            out["split_overlap"]["%s/%s" % (ver, split)] = {
                "rows": len(ids),
                "rows_entry_disjoint": int(keep.sum()),
                "entries": len({entry(p) for p in ids}),
                "entries_entry_disjoint": len({entry(p) for p in np.array(ids)[keep]}),
            }

    for ver in VERS:
        nc = NC[ver]
        for name, run, ckpt in RUNS:
            rec = {}
            for split in SPLITS:
                d = np.load(RESULTS / ver / "deep"
                            / ("%s__%s__seeded42_K25_%s.npz"
                               % (run, ckpt, split)), allow_pickle=True)
                ids = [str(i) for i in d["ids"]]
                keep = np.array([entry(pid) not in train_entries for pid in ids])
                p, y = load_probs(ver, run, ckpt, split)
                d0p, d0y = d0_pred(ver, run, ckpt, split)
                assert (d0y == y).all()
                rec[split] = {
                    "all": score(p, y, nc, (d0p, d0y)),
                    "entry_disjoint": score(p[..., keep, :], y[keep], nc,
                                            (d0p[keep], d0y[keep])),
                }
            out["runs"]["%s/%s" % (ver, name)] = rec

    dest = "experiments/results/review_round19_entryscore.json"
    with open(dest, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)

    print("split overlap (updated ids):")
    for split, s in out["split_overlap"].items():
        print("  %-4s %4d rows, %3d entries | entry-disjoint %4d rows, %3d "
              "entries" % (split, s["rows"], s["entries"],
                           s["rows_entry_disjoint"],
                           s["entries_entry_disjoint"]))
    print("\n%-12s %-4s %-6s %-7s %-7s %-7s %-7s %-7s %-7s"
          % ("run", "split", "rows", "single", "sd", "K25", "delta",
             "pair%", "AURC"))
    for key, rec in out["runs"].items():
        for split in SPLITS:
            for cond in ("all", "entry_disjoint"):
                r = rec[split][cond]
                print("%-12s %-4s %-6s %7.4f %7.4f %7.4f %+7.4f %7.2f "
                      "%.4f->%.4f"
                      % (key + ("*" if cond == "entry_disjoint" else ""),
                         split, r["n"], r["single_macro_f1_mean"],
                         r["single_macro_f1_sd"], r["k25_macro_f1"],
                         r["k25_minus_single_mean"],
                         100 * r["pairwise_disagreement"],
                         r["single_aurc_mean"], r["k25_aurc"]))
    print("\nwrote", dest, "(rows marked * are entry-disjoint)")


if __name__ == "__main__":
    main()
