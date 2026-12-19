#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-17 reviewer evidence: prevalence measure and inference-cost sweep.

Both analyses run on the existing 25-pass `.npz` caches only (CPU, seconds).

A. Common prevalence measure (reviewer 1, major comment 1)
   p_pair = P(two independent FPS draws disagree on the label of a sample),
   estimated exactly as the mean over all C(25,2) = 300 pass pairs.
   Reported alongside the "at least one change across 25 passes" rate so the
   SHREC and ModelNet40 numbers are read on matched constructions.

B. K sweep with independently sampled groups (reviewer 1, major comment 2)
   For K in {1,2,5,10,25} we draw G groups of K passes without replacement and
   recompute the mixture for each group. Reported per K:
     - mean / sd of macro-F1 and AURC across groups  (group-level variability)
     - residual label instability: probability that two independent K-groups
       disagree on a sample (finite-K variance that averaging does not remove)
     - fraction of groups whose test macro-F1 beats the recomputed external
       baseline, i.e. how often the benchmark conclusion is reached.

Outputs experiments/results/review_round17_prevalence.json and prints a digest.
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../..")

NC = {"paper": 97, "updated": 99}
VERS = ("paper", "updated")
SPLITS = ("val", "test")
KS = (1, 2, 5, 10, 25)
G = 400                      # groups per K (exhaustive when C(25,K) <= G)
RNG = np.random.default_rng(20261018)

# run -> checkpoint used in the paper tables
RUNS = [
    ("v3_noSynth_s2", "best_model"),
    ("v5_s1", "best_model"),
    ("v5_s2", "swa_model"),
    ("abl_noCutMix_s2", "best_model"),
    ("abl_focalg2_s2", "best_model"),
    ("abl_cbbeta_s2", "best_model"),
]
PRIMARY = ("v3_noSynth_s2", "best_model")


def cache(ver, run, ckpt, split):
    return ("experiments/results/%s/deep/%s__%s__seeded42_K25_%s.npz"
            % (ver, run, ckpt, split))


def load_probs(ver, run, ckpt, split):
    d = np.load(cache(ver, run, ckpt, split), allow_pickle=True)
    logp = d["scores"].astype(np.float32)          # (K,N,C) log-softmax
    y = d["labels"].astype(np.int64)
    p = np.exp(logp - logp.max(2, keepdims=True))
    p /= p.sum(2, keepdims=True)
    return p, y


def macro_f1(pred, y, C):
    # cm[pred, true]: rows are predictions, columns are ground truth
    cm = np.bincount(pred * C + y, minlength=C * C).reshape(C, C)
    tp = np.diag(cm).astype(np.float64)
    pred_tot = cm.sum(1).astype(np.float64)
    true_tot = cm.sum(0).astype(np.float64)
    present = true_tot > 0
    rec = np.divide(tp, true_tot, out=np.zeros_like(tp), where=true_tot > 0)
    pre = np.divide(tp, pred_tot, out=np.zeros_like(tp), where=pred_tot > 0)
    f1 = np.divide(2 * pre * rec, pre + rec, out=np.zeros_like(tp),
                   where=(pre + rec) > 0)
    return float(f1[present].mean())


def aurc(prob, y):
    conf = prob.max(1)
    corr = (prob.argmax(1) == y).astype(np.float64)
    order = np.argsort(-conf)
    corr = corr[order]
    n = len(y)
    risk = 1.0 - np.cumsum(corr) / (np.arange(n) + 1)
    return float(risk.mean())


def pairwise_disagreement(pred):
    """pred: (K,N) labels. Exact mean over all pass pairs."""
    K = pred.shape[0]
    tot = 0.0
    n_pairs = 0
    for a, b in itertools.combinations(range(K), 2):
        tot += float((pred[a] != pred[b]).mean())
        n_pairs += 1
    return tot / n_pairs


def group_sets(K):
    idx_all = list(itertools.combinations(range(25), K))
    if len(idx_all) <= G:
        return idx_all, True
    pick = RNG.choice(len(idx_all), size=G, replace=False)
    return [idx_all[i] for i in pick], False


def unlabeled(pred_groups):
    """Mean pairwise disagreement between independent groups, per sample."""
    if pred_groups.shape[0] < 2:
        return float("nan")
    d = np.zeros(pred_groups.shape[1], dtype=np.float64)
    cnt = 0
    for a, b in itertools.combinations(range(pred_groups.shape[0]), 2):
        d += (pred_groups[a] != pred_groups[b])
        cnt += 1
    return float((d / cnt).mean())


def main():
    frag = json.load(open("experiments/results/review_round8_fragility.json"))
    base = {v: frag[v]["externals_f1"]["kagaya_3D-Surfer"] for v in VERS}
    out = {"nc": NC, "G": G, "KS": list(KS),
           "external_f1_kagaya_3D_Surfer": base, "runs": {}}

    for run, ckpt in RUNS:
        key = "%s__%s" % (run, ckpt)
        out["runs"][key] = {}
        for ver in VERS:
            for split in SPLITS:
                p, y = load_probs(ver, run, ckpt, split)
                C = NC[ver]
                preds = p.argmax(2)                       # (K,N)
                single = np.array([macro_f1(preds[k], y, C)
                                   for k in range(preds.shape[0])])
                rec = {
                    "n": int(len(y)),
                    "pairwise_disagreement": pairwise_disagreement(preds),
                    "atleast_once_change": float(
                        (preds.max(0) != preds.min(0)).mean()),
                    "single_macro_f1_mean": float(single.mean()),
                    "single_macro_f1_sd": float(single.std(ddof=1)),
                    "single_macro_f1_min": float(single.min()),
                    "single_macro_f1_max": float(single.max()),
                }
                kk = {}
                for K in KS if run == PRIMARY[0] else (25,):
                    groups, exhaustive = group_sets(K)
                    f1s, aurcs, pred_groups = [], [], []
                    for idx in groups:
                        pm = p[list(idx)].mean(0)
                        pr = pm.argmax(1)
                        pred_groups.append(pr)
                        f1s.append(macro_f1(pr, y, C))
                        aurcs.append(aurc(pm, y))
                    f1s = np.array(f1s)
                    aurcs = np.array(aurcs)
                    kk[str(K)] = {
                        "n_groups": len(groups),
                        "exhaustive": bool(exhaustive),
                        "macro_f1_mean": float(f1s.mean()),
                        "macro_f1_sd": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
                        "macro_f1_q025": float(np.quantile(f1s, .025)),
                        "macro_f1_q975": float(np.quantile(f1s, .975)),
                        "aurc_mean": float(aurcs.mean()),
                        "aurc_sd": float(aurcs.std(ddof=1)) if len(aurcs) > 1 else 0.0,
                        "group_disagreement": unlabeled(np.array(pred_groups)),
                        "frac_above_external": float((f1s > base[ver]).mean()),
                    }
                    print("%-28s %-7s %-4s K=%-2d f1=%.4f±%.4f aurc=%.4f gdis=%.4f"
                          % (key, ver, split, K, kk[str(K)]["macro_f1_mean"],
                             kk[str(K)]["macro_f1_sd"], kk[str(K)]["aurc_mean"],
                             kk[str(K)]["group_disagreement"]))
                rec["k_sweep"] = kk
                out["runs"][key][ver + "_" + split] = rec

    dest = "experiments/results/review_round17_prevalence.json"
    with open(dest, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("wrote", dest)


if __name__ == "__main__":
    main()
