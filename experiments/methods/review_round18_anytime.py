#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-18 reviewer evidence: is MC-FPS only "conventional Monte Carlo averaging"?

Reviewer comment: the remedy relies on conventional Monte Carlo averaging rather
than introducing a substantial methodological advancement.  This script supplies
the four ingredients of an answer, all from the released 25-pass `.npz` caches
(CPU only, no new forward passes):

A. Anytime (sequential) MC-FPS -- adaptive stopping.
   Rule: consume the cached passes in draw order; stop as soon as the last s
   pass labels agree, cap K = 25.  Reported per stopping parameter s in {3,5,7,10}:
   mean/median passes consumed, fraction stopped before the cap, acc/bal/mac/
   AURC, and the label agreement with the K = 25 mixture.

B. Cost-matched fixed-K controls.
   The same metrics for fixed K in {1,2,3,5,7,8,10,15,25}, so the reader can see
   whether the adaptive rule beats simply spending the same average number of
   passes (fixed K = 8 for s = 7).  Paired bootstrap of the adaptive-vs-matched
   difference, per-sample paired over the split.

C. Aggregation-rule ablation at the deployed budget K = 25.
   probability mean (the deployed rule), log-probability mean, log-space
   geometric median (Weiszfeld), confidence-weighted mixture, consensus-
   reweighted mixture, and argmax majority vote.  Tests whether the deployed
   operator is an arbitrary choice or sits at an optimum of the family.

D. Per-sample certificate for the stopping rule.
   Given that s consecutive draws agree, the probability that a fresh draw
   disagrees is bounded by the Clopper-Pearson upper limit of a binomial with s
   successes out of s: rho_hat <= 1 - delta^(1/s), which is 11.3% at s = 25 and
   35% at s = 7 (delta = .05).  The bound is checked empirically: for samples
   that stopped at K_stop < 25 the *remaining* cached passes are held out and
   the observed disagreement rate of a fresh pass is computed directly.

E. Bias-variance bookkeeping: per-sample spread of the top-1 log-probability
   across passes, the sd-over-groups decay measured at group level, and the
   finite-K deficit of each fixed K relative to K = 25 (the budget-free proxy).

Protocol note: s is selected on validation only (highest validation macro-F1,
ties to the smaller mean K) and the selected value is what the test columns
report.  Absolute test levels are never used for any choice.

Output: experiments/results/review_round18_anytime.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../..")

NC = {"paper": 97, "updated": 99}
VERS = ("paper", "updated")
SPLITS = ("val", "test")
CAP = 25

RUNS = [("v3_noSynth_s2", "best_model"),   # baseline checkpoint of the paper
        ("v5_s2", "swa_model")]            # strongest configuration
EXTRA_UPDATED = [("riconv_large_v5_strat_s1", "swa_model"),
                 ("riconv_large_v5_strat_s2", "swa_model")]

S_LIST = (3, 5, 7, 10)
K_GRID = (1, 2, 3, 5, 7, 8, 10, 15, 25)
DELTA = 0.05                       # certificate confidence level
ALPHA = 0.05                       # CP two-sided tail used one-sided here
B_BOOT = 500
RNG = np.random.default_rng(20261216)


# ── loading and metrics ────────────────────────────────────────────────────────
def cache(ver, run, ckpt, split):
    return ("experiments/results/%s/deep/%s__%s__seeded42_K25_%s.npz"
            % (ver, run, ckpt, split))


def load(ver, run, ckpt, split):
    d = np.load(cache(ver, run, ckpt, split), allow_pickle=True)
    S = d["scores"].astype(np.float64)          # (25, N, C) per-pass log-softmax
    y = d["labels"].astype(np.int64)
    return S, y


def exp_normalise(S):
    """Per-pass probability vectors from the cached log-softmax."""
    p = np.exp(S)
    return p / p.sum(-1, keepdims=True)


def metrics(pred, prob, y):
    labels = sorted(set(y.tolist()))
    conf = prob.max(1)
    order = np.argsort(-conf)
    corr = (pred[order] == y[order]).astype(np.float64)
    n = len(y)
    risk = 1.0 - np.cumsum(corr) / np.arange(1, n + 1)
    return {
        "acc": float(accuracy_score(y, pred)),
        "bal": float(balanced_accuracy_score(y, pred)),
        "mac": float(f1_score(y, pred, average="macro", zero_division=0,
                              labels=labels)),
        "aurc": float(risk.mean()),
    }


# ── aggregation rules ─────────────────────────────────────────────────────────
def mix_prob_mean(S, K=None):
    """Deployed rule: mean of the per-pass probability vectors."""
    P = exp_normalise(S[:K])
    return P.mean(0)


def mix_log_mean(S, K=None):
    m = S[:K].mean(0)
    return exp_normalise(m)


def mix_geo_median(S, K=None, iters=60, tol=1e-9):
    """Weiszfeld geometric median of the per-pass log-probability vectors."""
    X = S[:K]                                   # (K,N,C)
    Xt = X.transpose(1, 0, 2)                   # (N,K,C)
    m = Xt.mean(1)                              # start at the arithmetic mean
    for _ in range(iters):
        d = np.linalg.norm(Xt - m[:, None, :], axis=2)      # (N,K)
        w = 1.0 / np.maximum(d, 1e-8)
        w /= w.sum(1, keepdims=True)
        m_new = (w[:, :, None] * Xt).sum(1)
        if np.abs(m_new - m).max() < tol:
            m = m_new
            break
        m = m_new
    return exp_normalise(m)


def mix_conf_weighted(S, K=None):
    """Weight each pass by its own top-1 probability."""
    P = exp_normalise(S[:K])
    w = P.max(-1)                               # (K,N)
    m = (w[:, :, None] * P).sum(0) / w.sum(0)[:, None]
    return m


def mix_consensus_weighted(S, K=None, rounds=2):
    """Weight each pass by the probability it assigns to the consensus class."""
    P = exp_normalise(S[:K])
    n = P.shape[1]
    cols = np.arange(n)
    cons = P.mean(0).argmax(1)
    w = P[:, cols, cons]
    for _ in range(rounds):
        cons = ((w[:, :, None] * P).sum(0) / w.sum(0)[:, None]).argmax(1)
        w = P[:, cols, cons]
    return (w[:, :, None] * P).sum(0) / w.sum(0)[:, None]


def mix_majority(S, K=None):
    """Row-normalised vote counts over the per-pass argmax labels."""
    P = exp_normalise(S[:K])
    pred = P.argmax(2)                          # (K,N)
    C = P.shape[2]
    N = P.shape[1]
    votes = np.zeros((N, C))
    for k in range(pred.shape[0]):
        votes[np.arange(N), pred[k]] += 1.0
    return votes / votes.sum(1, keepdims=True)


AGG_RULES = {
    "prob_mean": mix_prob_mean,                 # deployed in Sections 4.4 / 5.2
    "log_prob_mean": mix_log_mean,
    "geo_median_log": mix_geo_median,
    "conf_weighted": mix_conf_weighted,
    "consensus_weighted": mix_consensus_weighted,
    "majority_vote": mix_majority,
}


# ── anytime stopping ──────────────────────────────────────────────────────────
def anytime_stop(S, s, cap=CAP):
    """Consume passes in order; stop at the first k >= s with the last s labels
    equal; otherwise stop at the cap.  Returns per-sample stop index (1-based)
    and the label used at the stop (the common label of the agreeing window)."""
    pred = S[:cap].argmax(2)                    # (cap, N)
    N = pred.shape[1]
    stop = np.full(N, cap, dtype=np.int64)
    label = pred[cap - 1].copy()
    assigned = np.zeros(N, dtype=bool)
    for k in range(s, cap + 1):
        win = pred[k - s:k]                     # (s, N)
        agree = np.all(win == win[0], axis=0)
        newly = agree & ~assigned
        stop[newly] = k
        label[newly] = win[0][newly]
        assigned |= newly
    return stop, label


def anytime_prob(S, stop):
    """Probability mixture over the first `stop[n]` passes of sample n."""
    P = exp_normalise(S)
    cs = np.cumsum(P, axis=0)                   # (cap, N, C)
    mix = cs[stop - 1, np.arange(len(stop))] / stop[:, None]
    return mix


def paired_bootstrap(pred_a, pred_b, y, B=B_BOOT):
    """Paired bootstrap over samples for acc and macro-F1 of a - b."""
    n = len(y)
    labels = sorted(set(y.tolist()))
    acc_d, mac_d = [], []
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        yy = y[idx]
        acc_d.append(accuracy_score(yy, pred_a[idx]) - accuracy_score(yy, pred_b[idx]))
        mac_d.append(f1_score(yy, pred_a[idx], average="macro", zero_division=0,
                              labels=labels)
                     - f1_score(yy, pred_b[idx], average="macro", zero_division=0,
                                labels=labels))
    out = {}
    obs = {"acc": accuracy_score(y, pred_a) - accuracy_score(y, pred_b),
           "mac": f1_score(y, pred_a, average="macro", zero_division=0, labels=labels)
                  - f1_score(y, pred_b, average="macro", zero_division=0, labels=labels)}
    for name, arr in (("acc", np.array(acc_d)), ("mac", np.array(mac_d))):
        out[name] = {
            "delta": float(obs[name]),
            "boot_mean": float(arr.mean()),
            "lo": float(np.quantile(arr, .025)),
            "hi": float(np.quantile(arr, .975)),
            "p_gt0": float((arr > 0).mean()),
        }
    return out


# ── certificate ───────────────────────────────────────────────────────────────
def cp_upper(s, delta=DELTA):
    """Upper limit on P(a fresh draw disagrees) after s consecutive agreements.

    Clopper-Pearson one-sided lower limit on the agreement rate is delta^(1/s),
    so the disagreement rate is bounded by 1 - delta^(1/s)."""
    return float(1.0 - delta ** (1.0 / s))


def certificate_block(S, y, s_list=S_LIST):
    """For each s: coverage of the stopping rule, the CP bound it buys, and the
    held-out disagreement actually observed on the passes after the stop."""
    pred = S.argmax(2)                          # (cap, N)
    out = {}
    for s in s_list:
        stop, label = anytime_stop(S, s)
        mix = anytime_prob(S, stop).argmax(1)   # deployed prediction after stopping
        cert = stop < CAP
        # held-out check: passes after the stop, disagreement with the stop label
        obs, n_pairs = 0.0, 0
        for i in range(CAP):
            mask = cert & (i >= stop)           # pass i is held out for these
            if not mask.any():
                continue
            obs += float((pred[i][mask] != mix[mask]).sum())
            n_pairs += int(mask.sum())
        mix25 = mix_prob_mean(S)
        out[str(s)] = {
            "frac_certified": float(cert.mean()),
            "mean_k": float(stop.mean()),
            "median_k": float(np.median(stop)),
            "cp_upper": cp_upper(s),
            "heldout_disagree": float(obs / n_pairs) if n_pairs else float("nan"),
            "heldout_pairs": int(n_pairs),
            "agree_with_k25": float((mix[cert] == mix25.argmax(1)[cert]).mean())
            if cert.any() else float("nan"),
            "acc_certified": float((mix[cert] == y[cert]).mean()) if cert.any()
            else float("nan"),
            "acc_uncertified": float((mix[~cert] == y[~cert]).mean())
            if (~cert).any() else float("nan"),
        }
    # the all-25 rule: every pass must agree, CP bound with s = 25
    agree25 = np.all(pred == pred[0], axis=0)
    out["25"] = {
        "frac_certified": float(agree25.mean()),
        "mean_k": float(CAP),
        "median_k": float(CAP),
        "cp_upper": cp_upper(25),
        "heldout_disagree": float("nan"),
        "heldout_pairs": 0,
        "agree_with_k25": 1.0,
        "acc_certified": float((mix_prob_mean(S).argmax(1)[agree25]
                               == y[agree25]).mean()) if agree25.any() else float("nan"),
        "acc_uncertified": float((mix_prob_mean(S).argmax(1)[~agree25]
                                 == y[~agree25]).mean()) if (~agree25).any() else float("nan"),
    }
    return out


# ── per-run analysis ──────────────────────────────────────────────────────────
def analyse(ver, run, ckpt):
    key = "%s__%s" % (run, ckpt)
    res = {}
    for split in SPLITS:
        path = cache(ver, run, ckpt, split)
        if not os.path.exists(path):
            print("  skip (no cache):", path)
            continue
        S, y = load(ver, run, ckpt, split)
        P25 = mix_prob_mean(S)
        pred25 = P25.argmax(1)
        rec = {"n": int(len(y)), "k25": metrics(pred25, P25, y)}

        # B. fixed-K curve
        rec["fixed_k"] = {}
        for K in K_GRID:
            pr = mix_prob_mean(S, K)
            pd = pr.argmax(1)
            m = metrics(pd, pr, y)
            m["agree_with_k25"] = float((pd == pred25).mean())
            m["mac_deficit_vs_k25"] = float(rec["k25"]["mac"] - m["mac"])
            rec["fixed_k"][str(K)] = m

        # A + B. adaptive stopping and its cost-matched fixed controls
        rec["anytime"] = {}
        for s in S_LIST:
            stop, lab = anytime_stop(S, s)
            pr = anytime_prob(S, stop)
            pd = pr.argmax(1)
            m = metrics(pd, pr, y)
            mk = float(stop.mean())
            kf = int(round(mk))
            pf = mix_prob_mean(S, kf)
            pfixed = pf.argmax(1)
            m["mean_k"] = mk
            m["median_k"] = float(np.median(stop))
            m["frac_below_cap"] = float((stop < CAP).mean())
            m["agree_with_k25"] = float((pd == pred25).mean())
            m["label_agreement_with_stoplabel"] = float((pd == lab).mean())
            m["cost_matched_k"] = kf
            m["cost_matched"] = metrics(pfixed, pf, y)
            m["paired_vs_cost_matched"] = paired_bootstrap(pd, pfixed, y)
            m["paired_vs_k25"] = paired_bootstrap(pd, pred25, y)
            rec["anytime"][str(s)] = m

        # C. aggregation-rule ablation at K = 25
        rec["aggregation"] = {}
        for name, fn in AGG_RULES.items():
            pr = fn(S)
            pd = pr.argmax(1)
            m = metrics(pd, pr, y)
            m["agree_with_prob_mean"] = float((pd == pred25).mean())
            rec["aggregation"][name] = m

        # D. certificate
        rec["certificate"] = certificate_block(S, y)

        # E. bias-variance bookkeeping
        top1 = S[np.arange(CAP)[:, None], np.arange(len(y))[None, :], pred25[None, :]]
        rec["bias_variance"] = {
            "top1_logp_mean": float(top1.mean()),
            "top1_logp_sd_over_passes": float(top1.std(0, ddof=1).mean()),
            "top1_logp_sem_at_k": {
                str(K): float(top1[:K].std(0, ddof=1).mean() / np.sqrt(K))
                for K in (1, 2, 5, 10, 25)},
        }
        print("  %-32s %-7s %-4s K25 mac=%.4f | s=7 meanK=%.2f mac=%.4f "
              "fixed8 mac=%.4f" % (
                  key, ver, split, rec["k25"]["mac"],
                  rec["anytime"]["7"]["mean_k"], rec["anytime"]["7"]["mac"],
                  rec["fixed_k"]["8"]["mac"]))
        res[split] = rec
    return res


def select_s(out):
    """Pick s on validation only: best validation macro-F1, ties to smaller mean K."""
    sel = {}
    for ver in VERS:
        best = None
        for s in S_LIST:
            d = out["runs"]["v3_noSynth_s2__best_model"][ver]["val"]["anytime"][str(s)]
            key = (-d["mac"], d["mean_k"])
            if best is None or key < best[0]:
                best = (key, s)
        sel[ver] = {"s": best[1],
                    "val_mac": out["runs"]["v3_noSynth_s2__best_model"][ver]["val"]["anytime"][str(best[1])]["mac"],
                    "rule": "max validation macro-F1 over s in {3,5,7,10}; tie -> smaller mean K"}
    return sel


def main():
    out = {"nc": NC, "cap": CAP, "s_list": list(S_LIST), "k_grid": list(K_GRID),
           "delta": DELTA, "b_boot": B_BOOT,
           "protocol": ("passes consumed in cached draw order; stop at the first "
                        "k >= s whose last s labels agree, cap 25; s selected on "
                        "validation only"),
           "runs": {}}
    for run, ckpt in RUNS:
        key = "%s__%s" % (run, ckpt)
        out["runs"][key] = {}
        for ver in VERS:
            print("[%s] %s" % (key, ver))
            out["runs"][key][ver] = analyse(ver, run, ckpt)

    # robustness: updated-version retrained checkpoints, anytime + fixed K only
    out["extra_updated"] = {}
    for run, ckpt in EXTRA_UPDATED:
        key = "%s__%s" % (run, ckpt)
        rec = analyse("updated", run, ckpt)
        out["extra_updated"][key] = {
            sp: {"k25": rec[sp]["k25"],
                 "fixed_k": {k: rec[sp]["fixed_k"][k] for k in ("5", "8", "10", "25")},
                 "anytime": {s: {kk: rec[sp]["anytime"][s][kk] for kk in
                                 ("mean_k", "frac_below_cap", "acc", "mac", "aurc",
                                  "agree_with_k25")}
                             for s in rec[sp]["anytime"]}}
            for sp in rec}

    out["selected_s"] = select_s(out)
    dest = "experiments/results/review_round18_anytime.json"
    with open(dest, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("wrote", dest)


if __name__ == "__main__":
    main()
