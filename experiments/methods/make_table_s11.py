#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render Supplementary Table S11 (Section 5.11) from the cache JSON.

Zero-transcription: panel A comes from review_round17_retrain.json, panel B
(entry-disjoint scored rows, Round-19 M4) from review_round19_entryscore.json,
and panel C (entry-disjoint retraining, Round-19 M4) from
review_round19_entry.json. All are recomputed from the per-sample npz caches.
Run this after the corresponding review scripts and paste the stdout into
supplementary.md.

Usage:
  python -m experiments.methods.make_table_s11
"""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "experiments" / "results"

ORDER = [
    ("v5_s1 (original split)", "row order, seed 1"),
    ("v5_strat_s1 (stratified split)", "stratified, seed 1"),
    ("v5_s2 (original split)", "row order, seed 2"),
    ("v5_strat_s2 (stratified split)", "stratified, seed 2"),
]

ORDER_B = [
    ("paper/v3", "paper, v3"),
    ("paper/v5", "paper, v5-SWA"),
    ("updated/v3", "updated, v3"),
    ("updated/v5", "updated, v5-SWA"),
]

ORDER_C = [
    ("v5_entry_s1 (entry-disjoint)", "entry-disjoint, seed 1"),
    ("v5_entry_s2 (entry-disjoint)", "entry-disjoint, seed 2"),
]


def panel_b():
    d = json.load(open(RESULTS / "review_round19_entryscore.json"))
    head = ("| Run (version) | Rows | Val Mac single | Val Mac K = 25 | "
            "Val Δ (pp) | Val pair % | Val AURC s → K = 25 |")
    rows = [head, "|" + "---|" * 7]
    for key, label in ORDER_B:
        r = d["runs"][key]["val"]["entry_disjoint"]
        rows.append("| %s | %d | %s | %s | %s | %s | %s |" % (
            label, r["n"],
            "%.4f ±%.4f" % (r["single_macro_f1_mean"], r["single_macro_f1_sd"]),
            "%.4f" % r["k25_macro_f1"],
            "%+.2f" % (100 * r["k25_minus_single_mean"]),
            "%.2f" % (100 * r["pairwise_disagreement"]),
            "%.4f → %.4f" % (r["single_aurc_mean"], r["k25_aurc"])))
    return "\n".join(rows)


HEAD = ("| Run (partition, seed) | Val Mac single | Val Mac K = 25 | Val Δ (pp) "
        "| Val pair % | Val AURC s → K = 25 | Test Mac single | Test Mac K = 25 "
        "| Test Δ (pp) | Test pair % | Test AURC s → K = 25 | D0 Mac (val / test) |")


def full_row(r, label):
    v, t = r["val"], r["test"]
    d0 = "%s / %s" % (
        ("%.4f" % v["d0"]["macro_f1"]) if v["d0"] else "—",
        ("%.4f" % t["d0"]["macro_f1"]) if t["d0"] else "—")
    return "| %s | %s |" % (label, " | ".join([
        "%.4f ±%.4f" % (v["single_macro_f1_mean"], v["single_macro_f1_sd"]),
        "%.4f" % v["k25_macro_f1"],
        "%+.2f" % (100 * v["k25_minus_single_mean"]),
        "%.2f" % (100 * v["pairwise_disagreement"]),
        "%.4f → %.4f" % (v["single_aurc_mean"], v["k25_aurc"]),
        "%.4f ±%.4f" % (t["single_macro_f1_mean"], t["single_macro_f1_sd"]),
        "%.4f" % t["k25_macro_f1"],
        "%+.2f" % (100 * t["k25_minus_single_mean"]),
        "%.2f" % (100 * t["pairwise_disagreement"]),
        "%.4f → %.4f" % (t["single_aurc_mean"], t["k25_aurc"]),
        d0,
    ]))


def main():
    d = json.load(open(RESULTS / "review_round17_retrain.json"))
    print("\n".join([HEAD, "|" + "---|" * 12] +
                    [full_row(d["runs"][key], label) for key, label in ORDER]))
    print()
    print("Panel B — entry-disjoint validation rows "
          "(review_round19_entryscore.json):")
    print(panel_b())
    print()
    print("Panel C — entry-disjoint retraining (review_round19_entry.json):")
    d = json.load(open(RESULTS / "review_round19_entry.json"))
    print("\n".join([HEAD, "|" + "---|" * 12] +
                    [full_row(d["runs"][key], label) for key, label in ORDER_C]))


if __name__ == "__main__":
    main()
