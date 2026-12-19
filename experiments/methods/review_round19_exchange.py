#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-19 reviewer evidence: is the cached draw order exchangeable?

Reviewer item R3-01 asks how the exchangeability/independence of successive
cached draws was checked, since the per-sample certificate (Section 4.4,
Supplementary Table S12 Panel C) treats s consecutive agreements as s
independent Bernoulli trials.  The passes are the stored draws of one
checkpoint, so exchangeability is an assumption; this script measures the one
consequence of it that the caches can test -- whether the draw *position*
carries information.

Three checks, all CPU-only on the released 25-pass `.npz` caches:

A. Lag profile of pairwise disagreement.  For every lag l = 1..24 the mean
   disagreement over all pass pairs (i, i + l) is computed.  Exchangeable draws
   give a flat profile; a drifting RNG state or a warm-up effect would show up
   as a trend in lag or as a difference between early and late pass blocks.

B. Position effect.  Each pass i is compared with the K = 25 probability-mean
   mixture, giving per-index flip rates.  Equal rates across i is the marginal
   form of exchangeability.

C. Order sensitivity of the stopping rule.  The anytime rule of
   `review_round18_anytime.py` is re-run with the cached passes reversed.  If
   the order carries no information, coverage, mean passes and the held-out
   disagreement rate are unchanged apart from sampling noise.

None of these establishes independence -- only that the stored order does not
behave differently from a random order.  The manuscript states the assumption
and this record as the qualification.

Output: experiments/results/review_round19_exchange.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../..")

VERS = ("paper", "updated")
SPLITS = ("val", "test")
CAP = 25
RUNS = [("v3", "v3_noSynth_s2", "best_model"),
        ("v5", "v5_s2", "swa_model")]
S_PARAM = 7                               # certificate parameter reported
OUT = "experiments/results/review_round19_exchange.json"


def load(ver, run, ckpt, split):
    path = ("experiments/results/%s/deep/%s__%s__seeded42_K25_%s.npz"
            % (ver, run, ckpt, split))
    d = np.load(path, allow_pickle=True)
    return d["scores"].astype(np.float64), d["labels"].astype(np.int64)


def mix_prob_mean(S):
    P = np.exp(S)
    P = P / P.sum(-1, keepdims=True)
    return P.mean(0)


def lag_profile(pred):
    """Mean disagreement over pass pairs separated by each lag."""
    K = pred.shape[0]
    out = {}
    for lag in range(1, K):
        d = (pred[:-lag] != pred[lag:]).mean()
        out[str(lag)] = float(d)
    return out


def position_rate(pred, mix_pred):
    """Flip rate of each pass against the mixture, by pass index."""
    return [float((pred[i] != mix_pred).mean()) for i in range(pred.shape[0])]


def anytime(pred, s, order=None):
    """Stop at the first k >= s whose last s labels agree; cap at 25.

    Returns the per-sample number of passes, the certified flag, and the
    index of the pass used as the held-out check (the next unseen pass).
    """
    if order is not None:
        pred = pred[order]
    K, N = pred.shape
    used = np.full(N, K, dtype=np.int64)
    certified = np.zeros(N, dtype=bool)
    for n in range(N):
        seq = pred[:, n]
        for k in range(s, K + 1):
            if len(set(seq[k - s:k].tolist())) == 1:
                used[n] = k
                certified[n] = True
                break
    return used, certified


def held_out(pred, used):
    """Disagreement rate of the next unseen pass against the stopped label."""
    num = den = 0
    for n in range(pred.shape[1]):
        k = int(used[n])
        if k >= pred.shape[0]:
            continue
        lab = pred[k - 1, n]                 # last consumed pass
        den += 1
        if pred[k, n] != lab:
            num += 1
    return (float(num / den) if den else None), den


def run_side(pred, s):
    """Disagreement on the two sides of an s-agreement run.

    For every run of s equal labels ending at j, the pass after the run (j+1)
    and the pass before it (j-s) are compared with the run's label.  Time
    reversal symmetry of the draw sequence requires the two rates to agree.
    """
    K = pred.shape[0]
    a_num = a_den = b_num = b_den = 0
    for j in range(s - 1, K):
        seg = pred[j - s + 1:j + 1]
        m = (seg == seg[0:1]).all(0)
        if j + 1 < K:
            a_den += int(m.sum())
            a_num += int((pred[j + 1][m] != pred[j][m]).sum())
        if j - s >= 0:
            b_den += int(m.sum())
            b_num += int((pred[j - s][m] != pred[j - s + 1][m]).sum())
    return (a_num / a_den if a_den else None,
            b_num / b_den if b_den else None)


def main():
    res = {}
    for tag, run, ckpt in RUNS:
        for ver in VERS:
            for split in SPLITS:
                S, y = load(ver, run, ckpt, split)
                pred = S.argmax(-1)                       # (25, N)
                mix = mix_prob_mean(S).argmax(1)
                lags = lag_profile(pred)
                pos = position_rate(pred, mix)
                side_after, side_before = run_side(pred, S_PARAM)
                order_rev = np.arange(CAP)[::-1]
                fwd_used, fwd_cert = anytime(pred, S_PARAM)
                rev_used, rev_cert = anytime(pred, S_PARAM, order=order_rev)
                fwd_flip, fwd_n = held_out(pred, fwd_used)
                rev_flip, rev_n = held_out(pred[order_rev], rev_used)
                res["%s/%s/%s" % (tag, ver, split)] = {
                    "n": int(pred.shape[1]),
                    "lag_disagreement": lags,
                    "lag_min": float(min(lags.values())),
                    "lag_max": float(max(lags.values())),
                    "lag_spread_pp": float(100 * (max(lags.values())
                                                 - min(lags.values()))),
                    "position_flip": pos,
                    "run_side_after": side_after,
                    "run_side_before": side_before,
                    "position_min": float(min(pos)),
                    "position_max": float(max(pos)),
                    "position_spread_pp": float(100 * (max(pos) - min(pos))),
                    "coverage_fwd": float(fwd_cert.mean()),
                    "coverage_rev": float(rev_cert.mean()),
                    "mean_passes_fwd": float(fwd_used.mean()),
                    "mean_passes_rev": float(rev_used.mean()),
                    "heldout_fwd": fwd_flip,
                    "heldout_rev": rev_flip,
                    "heldout_n_fwd": fwd_n,
                    "heldout_n_rev": rev_n,
                }
                print("%-16s lag spread %.2f pp | position spread %.2f pp | "
                      "coverage %.4f / %.4f | held-out %.4f / %.4f"
                      % (tag + "/" + ver + "/" + split,
                         res["%s/%s/%s" % (tag, ver, split)]["lag_spread_pp"],
                         res["%s/%s/%s" % (tag, ver, split)]["position_spread_pp"],
                         fwd_cert.mean(), rev_cert.mean(),
                         fwd_flip, rev_flip))
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2, sort_keys=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
