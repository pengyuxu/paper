#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-17 reviewer evidence: ModelNet40 on the same measures as SHREC.

Reviewer 1 (major comment 1) asks for a pass-count-free disagreement measure
reported for both benchmarks, plus the distribution of benchmark scores across
passes. The PointNet++ SSG/MSG per-pass dumps (25 draws x 2,468 test objects)
are analysed here with the *same* functions used for SHREC in
`review_round17_prevalence.py`, so the two benchmarks are compared on one
definition:

  pairwise disagreement : exact mean over all C(25,2) = 300 pass pairs
  >=1 of 25            : fraction of objects whose 25 draws do not all agree
  K sweep              : G = 400 independently sampled groups of K passes

Inputs (shipped in the reproduction package):
  experiments/results/modelnet40/routeb_pointnet2_{ssg,msg}_cache.npz
  keys: logp (25, N, 40) float16 per-pass log-softmax, y (N,) int64

Output: experiments/results/review_round17_modelnet.json

Usage:
  python -m experiments.methods.review_round17_modelnet
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../..")

from experiments.methods.review_round17_prevalence import (  # noqa: E402
    KS, aurc, group_sets, macro_f1, pairwise_disagreement, unlabeled)

RESULTS = "experiments/results"
SRC = os.path.join(RESULTS, "modelnet40")
ARCHS = ("pointnet2_ssg", "pointnet2_msg")
C = 40


def load(arch):
    z = np.load(os.path.join(SRC, "routeb_%s_cache.npz" % arch))
    logp = z["logp"].astype(np.float32)
    y = z["y"].astype(np.int64)
    p = np.exp(logp - logp.max(2, keepdims=True))
    p /= p.sum(2, keepdims=True)
    return p, y


def main():
    out = {"nc": C, "ks": list(KS), "archs": {}}
    for arch in ARCHS:
        p, y = load(arch)
        preds = p.argmax(2)
        single_f1 = np.array([macro_f1(preds[k], y, C) for k in range(p.shape[0])])
        single_acc = np.array([(preds[k] == y).mean() for k in range(p.shape[0])])
        single_aurc = np.array([aurc(p[k], y) for k in range(p.shape[0])])
        rec = {
            "n": int(len(y)),
            "pairwise_disagreement": pairwise_disagreement(preds),
            "atleast_once_change": float((preds.max(0) != preds.min(0)).mean()),
            "single_acc_mean": float(single_acc.mean()),
            "single_acc_sd": float(single_acc.std(ddof=1)),
            "single_macro_f1_mean": float(single_f1.mean()),
            "single_macro_f1_sd": float(single_f1.std(ddof=1)),
            "single_macro_f1_min": float(single_f1.min()),
            "single_macro_f1_max": float(single_f1.max()),
            "single_aurc_mean": float(single_aurc.mean()),
            "k_sweep": {},
        }
        for K in KS:
            groups, exhaustive = group_sets(K)
            f1s, aurcs, pred_groups = [], [], []
            for idx in groups:
                pm = p[list(idx)].mean(0)
                pr = pm.argmax(1)
                pred_groups.append(pr)
                f1s.append(macro_f1(pr, y, C))
                aurcs.append(aurc(pm, y))
            f1s, aurcs = np.array(f1s), np.array(aurcs)
            rec["k_sweep"][str(K)] = {
                "n_groups": len(groups),
                "exhaustive": bool(exhaustive),
                "macro_f1_mean": float(f1s.mean()),
                "macro_f1_sd": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
                "macro_f1_q025": float(np.quantile(f1s, .025)),
                "macro_f1_q975": float(np.quantile(f1s, .975)),
                "aurc_mean": float(aurcs.mean()),
                "aurc_sd": float(aurcs.std(ddof=1)) if len(aurcs) > 1 else 0.0,
                "group_disagreement": unlabeled(np.array(pred_groups)),
            }
            print("%-14s K=%-2d f1=%.4f+-%.4f aurc=%.4f gdis=%.4f"
                  % (arch, K, rec["k_sweep"][str(K)]["macro_f1_mean"],
                     rec["k_sweep"][str(K)]["macro_f1_sd"],
                     rec["k_sweep"][str(K)]["aurc_mean"],
                     rec["k_sweep"][str(K)]["group_disagreement"]), flush=True)
        out["archs"][arch] = rec

    dest = os.path.join(RESULTS, "review_round17_modelnet.json")
    with open(dest, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("wrote", dest)


if __name__ == "__main__":
    main()
