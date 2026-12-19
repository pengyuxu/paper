#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-17 reviewer evidence: rotation x FPS 2 x 2 factorial at equal cost.

Reviewer 1 (comment 4) asks for rotation on/off crossed with FPS
fixed/randomized, holding checkpoint, number of passes and aggregation fixed.
All four cells are 25 forward passes over the v3 checkpoint with mean
log-probability aggregation, so only the two manipulated factors differ:

  rot off, FPS fixed : one seeded pass, identity input           (tta25 npz, view 0)
  rot on,  FPS fixed : 25 cube rotations, FPS pass 0 for all     (tta25 npz)
  rot off, FPS free  : 25 seeded passes, identity input          (seeded42_K25 npz)
  rot on,  FPS free  : 25 cube rotations, one random FPS draw per view
                                                               (tta25 ..._fpsrand npz)

Every number is recomputed from the released per-sample caches.

Usage:
  python -m experiments.methods.review_round17_factorial
"""
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[2] / "experiments" / "results"
RUN = "v3_noSynth_s2__best_model"
NC = {"paper": 97, "updated": 99}
SPLITS = ("val", "test")


def macro_f1(pred, y, C):
    cm = np.bincount(pred * C + y, minlength=C * C).reshape(C, C)
    tp = np.diag(cm)
    rec = tp / np.maximum(cm.sum(0), 1)
    pre = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * pre * rec / np.maximum(pre + rec, 1e-12)
    return float(f1[cm.sum(0) > 0].mean())


def bal_acc(pred, y, C):
    cm = np.bincount(pred * C + y, minlength=C * C).reshape(C, C)
    rec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    return float(rec[cm.sum(0) > 0].mean())


def aurc(conf, correct):
    order = np.argsort(-conf)
    c = correct[order].astype(np.float64)
    n = len(c)
    risk = 1.0 - np.cumsum(c) / np.arange(1, n + 1)
    return float(risk.mean())


def metrics(scores, y, C):
    """scores: (K, N, C) log-probabilities; mean log-probability aggregation."""
    mix = scores.mean(0).astype(np.float64)
    pred = mix.argmax(1)
    conf = mix.max(1)
    return {
        "acc": float((pred == y).mean()),
        "bal_acc": bal_acc(pred, y, C),
        "f1_macro": macro_f1(pred, y, C),
        "aurc": aurc(conf, pred == y),
    }


def load(ver, tag, split):
    p = RESULTS / ver / "deep" / ("%s__%s_%s.npz" % (RUN, tag, split))
    if not p.exists():
        return None
    z = np.load(p)
    return z["scores"], z["labels"]


def main():
    out = {"run": RUN, "cells": {}}
    for ver in ("paper", "updated"):
        C = NC[ver]
        for split in SPLITS:
            deep = load(ver, "seeded42_K25", split)
            tta = load(ver, "tta25", split)
            tta_r = load(ver, "tta25_fpsrand", split)
            cell = {}
            if deep is not None:
                S, y = deep
                cell["rot_off_fps_fixed"] = metrics(S[0:1], y, C)
                cell["rot_off_fps_free"] = metrics(S, y, C)
            if tta is not None:
                S, y = tta
                cell["rot_on_fps_fixed"] = metrics(S, y, C)
            if tta_r is not None:
                S, y = tta_r
                cell["rot_on_fps_free"] = metrics(S, y, C)
            if deep is not None and tta_r is not None:
                # Cell 4 vs cell 2: how much does adding rotation move the
                # FPS-averaged mixture? Also the per-pass correspondence
                # (view j under draw j vs identity under draw j), which tests
                # the rotation invariance that explains the coincidence.
                m_id = deep[0].mean(0).astype(np.float64)
                m_ro = tta_r[0].mean(0).astype(np.float64)
                same = m_id.argmax(1) == m_ro.argmax(1)
                per_pass = float(np.mean([
                    (tta_r[0][j].argmax(1) == deep[0][j].argmax(1)).mean()
                    for j in range(deep[0].shape[0])]))
                cell["fps_free_rotation_vs_identity"] = {
                    "same_pred_fraction": float(same.mean()),
                    "n_disagree": int((~same).sum()),
                    "mean_abs_logit_diff": float(np.abs(m_id - m_ro).mean()),
                    "max_abs_logit_diff": float(np.abs(m_id - m_ro).max()),
                    "per_pass_same_pred_mean": per_pass,
                }
            out["cells"]["%s_%s" % (ver, split)] = cell
            print(ver, split, json.dumps(cell, sort_keys=True), flush=True)

    dest = RESULTS / "review_round17_factorial.json"
    with open(dest, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("wrote", dest)


if __name__ == "__main__":
    main()
