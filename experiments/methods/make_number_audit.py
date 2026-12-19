"""Build the paper-number <-> cache cross-reference (Task 18, AC-7 / TR-18.1).

All numbers in the revised manuscript must come from generated caches. This
script does not recompute models; it orchestrates the already-generated table
CSVs / JSONs, extracts the headline numbers used in the abstract/conclusions,
runs cross-file consistency assertions, and renders ONE human-readable
cross-reference:

  experiments/results/paper_numbers_audit.md
  experiments/results/number_map.json

Every entry names the source artifact(s) and the generator command, so a
reviewer can trace each manuscript number to a cache. Original-submission
values (the pre-rerun PR manuscript, produced by the now-missing results_final
pipeline) are listed only as a documented baseline in the delta table, never
re-used as results.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../..")

import json
from pathlib import Path

import pandas as pd

from experiments.common import paths as vp

OUT = vp.RESULTS_DIR
VERSIONS = ("paper", "updated")

# table artifact -> (generator, cache lineage)
TABLES = {
    "Table 3 (single/MC-FPS K sweep)": (
        "tables/table2_mc.csv",
        "python -m experiments.methods.deep_analysis --version {v}",
        "deep/*seeded42_K25*.npz, deep/*first42_K1*.npz"),
    "Table 4 (ECE/AURC/BALD/flip)": (
        "tables/table3_diag.csv",
        "python -m experiments.methods.deep_analysis --version {v}",
        "deep/*seeded42_K25*.npz via diagnostics.all_diagnostics"),
    "Table 5 (D0/Ds/random/K25 modes)": (
        "tables/table4_modes.csv",
        "python -m experiments.methods.deep_analysis --version {v}",
        "deep/*first42_K1 (D0), deep/*gen42_K1 (Ds), deep/*seeded42_K25"),
    "Table 7 (rotation x FPS factorial)": (
        "review_round17_factorial.json (no CSV)",
        "python -m experiments.methods.review_round17_factorial",
        "deep/v3__*__tta25_{val,test}.npz, deep/v3__*__tta25_fpsrand_{val,test}.npz, "
        "deep/v3__*__seeded42_K25_{val,test}.npz"),
    "Supplementary Table S11 (alternative and entry-disjoint controls)": (
        "review_round17_retrain.json + review_round19_entry.json + "
        "review_round19_entryscore.json (no CSV)",
        "python -m experiments.methods.review_round17_retrain; "
        "python -m experiments.methods.review_round19_entry; "
        "python -m experiments.methods.review_round19_entryscore; "
        "python -m experiments.methods.make_table_s11",
        "deep/v5_s{1,2}__swa_model__seeded42_K25_{val,test}.npz, "
        "deep/riconv_large_v5_strat_s{1,2}__swa_model__seeded42_K25_{val,test}.npz, "
        "deep/riconv_large_v5_entry_s{1,2}__swa_model__seeded42_K25_{val,test}.npz, "
        "the released caches restricted to entry-disjoint rows, and the matching "
        "first42_K1 D0 caches"),
    "Supplementary Table S1 (classical members)": (
        "tables/table6_classical.csv",
        "python -m experiments.methods.make_table6 --version {v}",
        "descriptors/{dzd_c1,fpfh_c2,c4,guerra_*}_metrics.json"),
    "Supplementary Tables S2-S3 (fusion panels / winner's curse)": (
        "tables/table78_fusion.csv",
        "make_table78 + shrec-table-closeout/refresh_table78.py",
        "fusion/fusion_summary.json + 2025-10-01 classical panels"),
    "Supplementary Table S7 (training-recipe ablation)": (
        "tables/table9_ablation.csv",
        "python -m experiments.methods.make_table9 --version {v}",
        "4 abl/v3 best_model K25 npz + dzd_c1 + fpfh_c2"),
    "Table 8 (cross-method comparison)": (
        "tables/table10_crossmethod.csv",
        "python -m experiments.methods.make_table10 --version {v}",
        "history/*grid.csv + barisin json + fusion_summary.json"),
    "Supplementary Table S8 (accuracy by class size)": (
        "tables/table17_groupsize.csv",
        "python -m experiments.methods.make_table17 --version {v}",
        "v3 K1/K25 + v5 K25 + c1/c2 + train_set_2.csv"),
    "Table 6 (ModelNet40 replication)": (
        "review_round17_modelnet.json (no CSV)",
        "python -m experiments.methods.review_round17_modelnet",
        "modelnet40/routeb_pointnet2_{ssg,msg}_cache.npz (25 x 2468 x 40, "
        "regenerated bit-identically by route_b_eval.py)"),
    "Supplementary Table S9 (prevalence, six checkpoints)": (
        "review_round17_prevalence.json (no CSV)",
        "python -m experiments.methods.review_round17_prevalence",
        "deep/*__seeded42_K25_{val,test}.npz, 300 pass pairs"),
    "Supplementary Table S10 (K sweep / group variability / latency)": (
        "review_round17_prevalence.json + review_round17_latency.json",
        "python -m experiments.methods.review_round17_prevalence; "
        "python -m experiments.methods.review_round17_latency",
        "deep/v3__*__seeded42_K25_{val,test}.npz (G = 400 resampled groups)"),
    "Fig. S2 (per-class / confusion)": (
        "tables/perclass_final.csv, confusion_final.csv",
        "python -m experiments.methods.make_table17 --version {v}",
        "Final panel = v5_s2_swa K25 + dzd_c1 + fpfh_c2"),
}

# Original manuscript headline numbers (pre-rerun; documented baseline only).
ORIG = {
    "flip_val": 0.159,
    "v3_val_singlemac": 0.862, "v3_val_k25mac": 0.894,
    "bald_val": 0.035,
    "v5s2_k25_test_mac": 0.8991,
    "final_test_acc": 0.9479, "final_test_bal": 0.9148,
    "final_test_mac": 0.9225,
    "p11_test_mac": 0.9200, "p7_test_mac": 0.8968,
    "tta_test_mac": 0.8899,
}


def deep(v):
    return json.load(open(OUT / v / "deep" / "deep_analysis.json"))


def entry(d, run, K=25):
    return [x for x in d if x["run"] == run and x["K"] == K][0]


def headlines(v):
    d = deep(v)
    v3 = entry(d, "v3_noSynth_s2", 25)
    s2 = entry(d, "v5_s2", 25)
    f = json.load(open(OUT / v / "fusion" / "fusion_summary.json"))
    fac = json.load(open(OUT / "review_round17_factorial.json"))["cells"]
    mn = json.load(open(OUT / "review_round17_modelnet.json"))["archs"]
    rt = json.load(open(OUT / "review_round17_retrain.json"))["runs"]
    ssg, msg = mn["pointnet2_ssg"], mn["pointnet2_msg"]
    tt_id = fac["%s_test" % v]["rot_off_fps_fixed"]
    tt_25 = fac["%s_test" % v]["rot_on_fps_fixed"]
    vv, vt = v3["splits"]["val"], v3["splits"]["test"]
    s2t = s2["splits"]["test"]["curve"]["25"]

    def curve(e, sp, k):
        return e["splits"][sp]["curve"][str(k)]

    h = {
        "flip_val": vv["diag"]["flip_rate"],
        "flip_test": vt["diag"]["flip_rate"],
        "v3_val_singlemac": vv["single_mean_mac"],
        "v3_val_k25mac": curve(v3, "val", 25)["mac"],
        "v3_test_singlemac": vt["single_mean_mac"],
        "v3_test_k25acc": curve(v3, "test", 25)["acc"],
        "v3_test_k25bal": curve(v3, "test", 25)["bal"],
        "v3_test_k25mac": curve(v3, "test", 25)["mac"],
        "bald_val": vv["diag"]["bald_mean"],
        "bald_test": vt["diag"]["bald_mean"],
        "ece_val_k25": vv["diag"]["ece15"],
        "ece_test_k25": vt["diag"]["ece15"],
        "aurc_val_k25": vv["diag"]["aurc"],
        "aurc_test_k25": vt["diag"]["aurc"],
        "v5s2_k25_test_acc": s2t["acc"],
        "v5s2_k25_test_bal": s2t["bal"],
        "v5s2_k25_test_mac": s2t["mac"],
        "final_val_acc": f["final"]["val"]["acc"],
        "final_val_bal": f["final"]["val"]["bal_acc"],
        "final_val_mac": f["final"]["val"]["f1_macro"],
        "final_test_acc": f["final"]["test"]["acc"],
        "final_test_bal": f["final"]["test"]["bal_acc"],
        "final_test_mac": f["final"]["test"]["f1_macro"],
        "p11_argmax_test_mac": f["p11_argmax"]["test"]["f1_macro"],
        "p11_onse_test_mac": f["p11_onse"]["test"]["f1_macro"],
        "p7_test_mac": float(pd.read_csv(
            OUT / v / "tables" / "table78_fusion.csv")
            .query("panel=='p7' and selection=='onse'")["test_mac"].iloc[0]),
        "tta_test_id_mac": float(tt_id["f1_macro"]),
        "tta_test_k25_mac": float(tt_25["f1_macro"]),
        "tta_test_k25_acc": float(tt_25["acc"]),
        "mn_pair_disagree": float(ssg["pairwise_disagreement"]),
        "mn_ssg_acc": float(ssg["single_acc_mean"]),
        "mn_ssg_mac_single": float(ssg["single_macro_f1_mean"]),
        "mn_ssg_mac_k25": float(ssg["k_sweep"]["25"]["macro_f1_mean"]),
        "mn_ssg_ge1": float(ssg["atleast_once_change"]),
        "mn_msg_acc": float(msg["single_acc_mean"]),
        "mn_msg_mac_single": float(msg["single_macro_f1_mean"]),
        "mn_msg_mac_k25": float(msg["k_sweep"]["25"]["macro_f1_mean"]),
        "mn_msg_ge1": float(msg["atleast_once_change"]),
        # Section 5.11 / Supplementary Table S11 (alternative partition)
        "rt_strat_dval_s1": float(rt["v5_strat_s1 (stratified split)"]["val"]
                                  ["k25_minus_single_mean"]),
        "rt_strat_dval_s2": float(rt["v5_strat_s2 (stratified split)"]["val"]
                                  ["k25_minus_single_mean"]),
        "rt_strat_dtest_s1": float(rt["v5_strat_s1 (stratified split)"]["test"]
                                   ["k25_minus_single_mean"]),
        "rt_strat_dtest_s2": float(rt["v5_strat_s2 (stratified split)"]["test"]
                                   ["k25_minus_single_mean"]),
        "rt_row_dval_s1": float(rt["v5_s1 (original split)"]["val"]
                                ["k25_minus_single_mean"]),
        "rt_row_dval_s2": float(rt["v5_s2 (original split)"]["val"]
                                ["k25_minus_single_mean"]),
        "rt_row_dtest_s1": float(rt["v5_s1 (original split)"]["test"]
                                 ["k25_minus_single_mean"]),
        "rt_row_dtest_s2": float(rt["v5_s2 (original split)"]["test"]
                                 ["k25_minus_single_mean"]),
        "rt_strat_pair_val": float(rt["v5_strat_s1 (stratified split)"]["val"]
                                   ["pairwise_disagreement"]),
        "rt_strat_pair_test": float(rt["v5_strat_s1 (stratified split)"]["test"]
                                    ["pairwise_disagreement"]),
    }
    return h


def check_consistency(v, h, fails):
    # final matches table78 and table10 rows
    t78 = pd.read_csv(OUT / v / "tables" / "table78_fusion.csv")
    fr = t78.query("panel=='final'").iloc[0]
    for col, key in (("test_acc", "final_test_acc"),
                     ("test_bal", "final_test_bal"),
                     ("test_mac", "final_test_mac")):
        if abs(fr[col] - h[key]) > 1e-9:
            fails.append("%s final %s table78!=summary" % (v, key))
    t10 = pd.read_csv(OUT / v / "tables" / "table10_crossmethod.csv")
    ours = t10[t10.method == "ours_Final"].iloc[0]
    if abs(ours["mac"] - h["final_test_mac"]) > 1e-4:
        fails.append("%s final mac table10!=summary" % v)
    # v3 K25 in table9 standalone == deep_analysis
    t9 = pd.read_csv(OUT / v / "tables" / "table9_ablation.csv")
    r = t9[(t9.block == "standalone") &
           (t9.run == "v3_noSynth_s2") & (t9.split == "test")].iloc[0]
    if abs(r["f1_macro"] - h["v3_test_k25mac"]) > 1e-9:
        fails.append("%s v3 K25 mac table9!=deep_analysis" % v)


def main():
    nmap, fails = {}, []
    for v in VERSIONS:
        h = headlines(v)
        nmap[v] = h
        check_consistency(v, h, fails)
    with open(OUT / "number_map.json", "w") as fp:
        json.dump(nmap, fp, indent=2)

    L = ["# Paper number <-> cache cross-reference (Task 18)",
         "",
         "Every number in the revised manuscript is generated from a cache; "
         "no result is hand-typed. Rounding in the prose is to 3-4 decimals "
         "of the values below.", ""]
    for title, (rel, gen, lineage) in TABLES.items():
        L += ["## %s" % title,
              "- artifact: `experiments/results/<version>/%s`" % rel,
              "- generator: `%s`" % gen,
              "- cache lineage: %s" % lineage, ""]

    L += ["## Headline numbers (abstract / conclusions)", ""]
    keys = [k for k in nmap["paper"]]
    L.append("| key | paper | updated | original manuscript (baseline only) |")
    L.append("|---|---|---|---|")
    for k in keys:
        ov = ORIG.get(k, "")
        L.append("| %s | %.4f | %.4f | %s |" % (
            k, nmap["paper"][k], nmap["updated"][k],
            ("%.4f" % ov) if isinstance(ov, float) else "—"))
    L += ["", "## Cross-file consistency assertions", ""]
    if fails:
        L += ["FAIL:"] + ["- %s" % x for x in fails]
    else:
        L.append("PASS: final panel identical across fusion_summary / "
                 "table78 / table10; v3 K25 mac identical across "
                 "deep_analysis / table9 for both versions.")
    L += ["", "## Reproduction deltas (see manuscript Supplementary Section S2)",
          "The original results_final caches and the a_layer classical code "
          "were unavailable; all rerun numbers come from regenerated "
          "8,192-point clouds, retrained checkpoints, and rebuilt FPFH/3DZD "
          "descriptors. Qualitative findings reproduce; absolute levels "
          "differ and are disclosed in Sec. 6.4."]
    (OUT / "paper_numbers_audit.md").write_text("\n".join(L) + "\n")
    print("headlines (paper / updated):")
    for k in keys:
        print("  %-22s %.4f / %.4f" % (k, nmap["paper"][k], nmap["updated"][k]))
    print("consistency:", "FAIL %s" % fails if fails else "PASS")
    print("wrote experiments/results/paper_numbers_audit.md and number_map.json")


if __name__ == "__main__":
    main()
