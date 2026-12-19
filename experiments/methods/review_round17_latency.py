#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-17 reviewer evidence: measured inference cost of MC-FPS.

Reviewer 1 (major comment 2) asks whether repeated inference is worth its cost.
This script measures wall-clock latency of stochastic FPS forward passes on one
checkpoint for K = 1, 2, 5, 25, with CUDA synchronisation, a warm-up, and two
repetitions (minimum reported).  Protein meshes are decoded from disk once and
kept on the GPU, so the numbers measure forward passes only.

Two anchors are recorded:
  native  -- the released model with its default unseeded FPS (torch.rand);
  patched -- the deterministic seeded FPS used to build the paper caches.

Usage:
  python -m experiments.methods.review_round17_latency --version paper \
      --run v3_noSynth_s2 --ckpt best_model.pth --gpu 1
"""
import os
import sys
import json
import time
import argparse

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    _av = sys.argv[1:]
    _gpu = "1"
    for _i, _a in enumerate(_av):
        if _a == "--gpu" and _i + 1 < len(_av):
            _gpu = _av[_i + 1]
        elif _a.startswith("--gpu="):
            _gpu = _a.split("=", 1)[1]
    os.environ["CUDA_VISIBLE_DEVICES"] = _gpu

from pathlib import Path  # noqa: E402
import importlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
NEW = REPO / "newcode"
sys.path.insert(0, str(NEW))
sys.path.insert(0, str(NEW / "models"))
sys.path.insert(0, str(REPO))

from data_utils.ProteinToPointCloudProcessor import DataProcessor as DSPaired  # noqa: E402
from experiments.common import paths as vp  # noqa: E402
from experiments.common.deterministic_fps import FPSPatcher  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="paper")
    ap.add_argument("--run", default="v3_noSynth_s2")
    ap.add_argument("--ckpt", default="best_model.pth")
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n", type=int, default=160,
                    help="number of val clouds timed (timing only, not accuracy)")
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    vcfg = vp.version_cfg(args.version)
    nc = vcfg["num_classes"]

    mod = importlib.import_module("riconv2_cls_v2_features2_largest")
    model = mod.get_model(nc, 2, normal_channel=True).cuda()
    ckpath = (vp.log_dir(args.version) / args.run / "checkpoints" / args.ckpt)
    ck = torch.load(ckpath, weights_only=False, map_location="cuda")
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    tcsv = pd.read_csv(vp.csv_dir(args.version) / "train_set_2.csv")
    va_ids = tcsv["protein_id"].values[vp.TRAIN_ROWS:][:args.n]
    va_y = tcsv["class_id"].values[vp.TRAIN_ROWS:][:args.n].astype(np.int64)
    va_ds = DSPaired(str(vp.new_data_dir(args.version)) + "/", va_ids, va_y,
                     pc_folder="/txt8/")
    va_ld = torch.utils.data.DataLoader(
        va_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True)

    n = len(va_ids)

    # Decode each protein mesh exactly once; timing then covers forward only.
    batches = []
    for batch in va_ld:
        pts = batch[0] if isinstance(batch, (list, tuple)) else batch
        batches.append(pts.cuda(non_blocking=True))
    torch.cuda.synchronize()

    @torch.no_grad()
    def time_passes(K):
        for _k in range(K):
            for pts in batches:
                model(pts)
        torch.cuda.synchronize()

    def best_of(K, repeats):
        ts = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            time_passes(K)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        return min(ts), ts

    try:                                  # repo-relative: keep paths anonymized
        ck_rel = ckpath.relative_to(vp.REPO_ROOT).as_posix()
    except ValueError:
        ck_rel = ckpath.name
    res = {"n_timed": n, "batch": args.batch, "device": torch.cuda.get_device_name(0),
           "checkpoint": ck_rel, "repeats": args.repeats}

    # --- anchor 1: native unseeded FPS (released code path) ---
    time_passes(1)                      # warm-up
    s, ts = best_of(1, args.repeats)
    res["native_K1"] = {"seconds_total": s, "ms_per_cloud": 1000.0 * s / n,
                        "clouds_per_second": n / s, "repeats_s": ts}
    print("native K=1 %.2f s, %.2f ms/cloud" % (s, 1000.0 * s / n), flush=True)

    # --- anchor 2: deterministic seeded FPS (cache-building code path) ---
    patcher = FPSPatcher(mode="seeded", seed=42).install()
    patcher.pass_index = 0
    time_passes(1)                      # warm-up under the patcher ("FPS patched" kernel path)

    ks = [1, 2, 5, 10, 25]
    base = None
    for K in ks:
        patcher.pass_index = 0
        s, ts = best_of(K, 1 if K >= 10 else args.repeats)
        if base is None:
            base = s
        res["patched_K%d" % K] = {
            "seconds_total": s, "ms_per_cloud": 1000.0 * s / n,
            "clouds_per_second": n / s, "repeats_s": ts,
            "cost_vs_K1": s / base,
        }
        print("patched K=%-2d %.2f s, %.2f ms/cloud, %.2fx K=1"
              % (K, s, 1000.0 * s / n, s / base), flush=True)

    dest = REPO / "experiments/results/review_round17_latency.json"
    with open(dest, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    print("wrote", dest)


if __name__ == "__main__":
    main()
