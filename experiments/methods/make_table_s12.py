#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render Supplementary Table S12 (main-text Section 5.12) from the cache JSON.

Zero-transcription: every cell comes from review_round18_anytime.json, which is
itself recomputed from the per-sample npz caches. Run after
`python -m experiments.methods.review_round18_anytime` and paste the stdout into
supplementary.md.

Usage:
  python -m experiments.methods.make_table_s12
"""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "experiments" / "results"
RUN = "v3_noSynth_s2__best_model"
VERS = ("paper", "updated")

AGG_ORDER = [
    ("prob_mean", "probability mean (deployed)"),
    ("log_prob_mean", "log-probability mean"),
    ("geo_median_log", "log-space geometric median"),
    ("conf_weighted", "confidence-weighted mixture"),
    ("consensus_weighted", "consensus-reweighted mixture"),
    ("majority_vote", "argmax majority vote"),
]


def pv(runs, fn):
    """paper / updated cell for a per-version quantity."""
    return " / ".join(fn(runs[v]) for v in VERS)


def dec(x, nd=4):
    """Fixed-point with the leading zero dropped (paper's metric style: .8676)."""
    s = "%.*f" % (nd, x)
    return s[1:] if s.startswith("0.") else s


def pct(x):
    """Percentage with the leading zero dropped (.6%), same house style."""
    s = "%.1f%%" % (100 * x)
    return s[1:] if s.startswith("0.") else s


def join(vals):
    """paper / updated cell; a dash on both sides collapses to one dash."""
    return "—" if all(v == "—" for v in vals) else " / ".join(vals)


def main():
    d = json.load(open(RESULTS / "review_round18_anytime.json"))
    runs = d["runs"][RUN]
    out = []

    # ── Panel A: anytime stopping and cost-matched fixed-K controls ────────────
    out.append("PANEL A")
    out.append("| Rule | Mean K (val) | Val Mac | Val AURC | Test Mac | Test AURC "
               "| Test agreement with K = 25 |")
    out.append("|" + "---|" * 7)
    for K in ("5", "8", "10", "25"):
        out.append("| fixed K = %s | %s | %s | %s | %s | %s | %s |" % (
            K,
            "—",
            pv(runs, lambda r, K=K: dec(r["val"]["fixed_k"][K]["mac"])),
            pv(runs, lambda r, K=K: "%.2f" % (1000 * r["val"]["fixed_k"][K]["aurc"])),
            pv(runs, lambda r, K=K: dec(r["test"]["fixed_k"][K]["mac"])),
            pv(runs, lambda r, K=K: "%.2f" % (1000 * r["test"]["fixed_k"][K]["aurc"])),
            pv(runs, lambda r, K=K: dec(r["test"]["fixed_k"][K]["agree_with_k25"])),
        ))
    for s in ("5", "7", "10"):
        out.append("| anytime s = %s | %s | %s | %s | %s | %s | %s |" % (
            s,
            pv(runs, lambda r, s=s: "%.2f" % r["val"]["anytime"][s]["mean_k"]),
            pv(runs, lambda r, s=s: dec(r["val"]["anytime"][s]["mac"])),
            pv(runs, lambda r, s=s: "%.2f" % (1000 * r["val"]["anytime"][s]["aurc"])),
            pv(runs, lambda r, s=s: dec(r["test"]["anytime"][s]["mac"])),
            pv(runs, lambda r, s=s: "%.2f" % (1000 * r["test"]["anytime"][s]["aurc"])),
            pv(runs, lambda r, s=s: dec(r["test"]["anytime"][s]["agree_with_k25"])),
        ))

    # ── Panel B: aggregation-rule ablation at K = 25 ───────────────────────────
    out.append("")
    out.append("PANEL B")
    out.append("| Aggregation rule | Val Mac | Val AURC | Test Mac | Test AURC |")
    out.append("|" + "---|" * 5)
    for key, label in AGG_ORDER:
        out.append("| %s | %s | %s | %s | %s |" % (
            label,
            pv(runs, lambda r, k=key: dec(r["val"]["aggregation"][k]["mac"])),
            pv(runs, lambda r, k=key: "%.2f" % (1000 * r["val"]["aggregation"][k]["aurc"])),
            pv(runs, lambda r, k=key: dec(r["test"]["aggregation"][k]["mac"])),
            pv(runs, lambda r, k=key: "%.2f" % (1000 * r["test"]["aggregation"][k]["aurc"])),
        ))

    # ── Panel C: per-sample certificate ───────────────────────────────────────
    out.append("")
    out.append("PANEL C")
    out.append("| Stopping parameter s | Certified, val | Certified, test "
               "| Clopper–Pearson bound | Held-out disagreement, val "
               "| Held-out disagreement, test | Agreement with K = 25, test |")
    out.append("|" + "---|" * 7)

    for s in ("3", "5", "7", "10", "25"):
        cert_val = join([pct(runs[v]["val"]["certificate"][s]["frac_certified"]) for v in VERS])
        cert_test = join([pct(runs[v]["test"]["certificate"][s]["frac_certified"]) for v in VERS])
        ho = join([pct(runs[v]["val"]["certificate"][s]["heldout_disagree"])
                   if runs[v]["val"]["certificate"][s]["heldout_pairs"] else "—"
                   for v in VERS])
        ho_t = join([pct(runs[v]["test"]["certificate"][s]["heldout_disagree"])
                     if runs[v]["test"]["certificate"][s]["heldout_pairs"] else "—"
                     for v in VERS])
        ag = " / ".join(dec(runs[v]["test"]["certificate"][s]["agree_with_k25"])
                        for v in VERS)
        out.append("| s = %s | %s | %s | %s | %s | %s | %s |" % (
            s, cert_val, cert_test, dec(runs["paper"]["val"]["certificate"][s]["cp_upper"], 3),
            ho, ho_t, ag))
    print("\n".join(out))

    sel = d["selected_s"]
    print("\nSELECTED s: " + ", ".join(
        "%s s=%d (val mac %.4f)" % (v, sel[v]["s"], sel[v]["val_mac"]) for v in VERS))


if __name__ == "__main__":
    main()
