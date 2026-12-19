# Reproduction Package

**Anonymous repository:** https://anonymous.4open.science/r/paper-0794

Reproduction package for *"Seed Sensitivity of Farthest-Point Sampling in
RIConv++ and PointNet++: Evidence, Consequences, and a Training-Free Remedy"*
(SHREC 2025 protein shape classification track; two dataset versions).

Everything in this package is **zero-transcription**: every number in every
table and figure is recomputed from the per-sample prediction caches
(`.npz` / `.json` / `.csv`) shipped here. No value is hand-entered.

---

## 1. What can be reproduced from this package alone

| Output | Command (from package root) | Runtime |
|---|---|---|
| All manuscript tables (paper + updated versions) | `python3 experiments/methods/make_manuscript_tables_dual.py` | < 1 min, CPU |
| Revision-only tables (6, 7, S9–S12) | `python3 experiments/methods/review_round17_{modelnet,factorial,prevalence,retrain}.py`, `review_round18_anytime.py`, then `make_table_s11.py` and `make_table_s12.py` | < 10 min, CPU |
| Entry-disjoint controls (Supplementary Table S11 Panels B–C; main-text Section 5.11) | `python3 experiments/methods/review_round19_entryscore.py`, `review_round19_entry.py`, then `make_table_s11.py` | < 1 min, CPU |
| Exchangeability checks behind the certificate (Supplementary Section S7) | `python3 experiments/methods/review_round19_exchange.py` | < 3 min, CPU |
| Figs. 1, 2 (data-driven figures) | `python3 experiments/methods/regenerate_figures.py` | < 1 min, CPU |
| Fig. S1 (framework diagram) | `python3 experiments/methods/make_fig1_framework.py` | seconds |
| Fig. 3 (baseline comparison) | `python3 experiments/methods/make_fig3_method_comparison.py` | seconds |
| Graphical abstract | `python3 experiments/methods/make_graphical_abstract.py` | seconds |
| Headline-number audit | `python3 experiments/methods/make_number_audit.py` | seconds |
| Independent 433-row verification (npz → metrics, |diff| ≤ 3.2e-3) | `python3 experiments/methods/final_verification.py` | < 5 min, CPU |

Run all commands from the **package root** (scripts use
`experiments/...`-relative paths; `paths.py` resolves the repo root from its
own location).

`experiments/results/verification_report.csv` (shipped) is the reference
output of the verification stage: 433 rows, `PASS` on every row. 417 rows match
the recorded values exactly; 13 more differ by at most 2e-6 (float16 vs
float64 averaging of AURC and related aggregates), and the three largest are
`max_abs_logit_diff` entries of the cell-4 vs cell-2 comparison, where the
reference JSON averaged in float16 and this stage in float64: one value out of
~1.8e5 differs by at most 3.2e-3, i.e. one float16 spacing at log-probability
magnitude ~10. The 129 rows added in this revision comprise 73 Section 5.12
rows (`kind` in `anytime`, `anytime_agg`, `anytime_cert`) and 56 Section 5.11
entry-disjoint retraining rows (two runs × val/test × 14 metrics). The anytime
rows re-derive the stopping rule with a per-sample reference implementation and
match exactly; the entry rows independently recompute the two new runs from
their K25 and D0 NPZ caches.

## 2. Package layout

```
repro_package/
├── README.md                        this file
├── requirements.txt                 pinned Python dependencies
├── experiments/
│   ├── common/                      metrics_lib, stats_lib (mc_aggregate),
│   │                                deterministic_fps, rot_tta, paths, diagnostics
│   ├── preprocess/                  VTK mesh -> 8192-pt cloud (build + verify)
│   ├── descriptors/                 3DZD / FPFH / Guerra-potential builders
│   ├── methods/                     dumps, member training/eval, fusion panels,
│   │                                table renderers, figures, audit, verification
│   ├── scheduler/                   training queue helper
│   ├── tests/                       FPS-determinism probe and GPU helpers
│   ├── run_env.sh                   CUDA/cuDNN LD_LIBRARY_PATH fix + seeds
│   └── results/                     ALL CACHES (see §4) + expected outputs
├── results/                         external baselines' per-sample submissions
│                                    (Tatsuma, Kagaya, Guerra, He, Tehrani, Yang,
│                                    Li, Peng + Barisin; Table 7 Block B source)
├── work/clouds/txt8/0_pc.npy        one illustrative 8192-pt cloud (graphical abstract)
└── figures/                         rendered PNGs (expected outputs)
```

## 3. Environment

Python 3.8; the pinned versions we used are in `requirements.txt`
(numpy 1.24.4, pandas 2.0.3, scikit-learn 1.3.2, scipy 1.10.1,
matplotlib 3.7.5). Stages A–G below are CPU-only and need no torch;
torch 2.3.0+cu121 is only required if you want to regenerate the `.npz`
caches from checkpoints (Stage D needs a CUDA GPU).

If your machine has a system CUDA whose cuDNN mismatches the pip torch
build, `source experiments/run_env.sh` first (it strips the offending
`LD_LIBRARY_PATH` entries and fixes seeds).

## 4. Cache formats (the provenance contract)

All metrics in the paper are defined on these caches:

* `experiments/results/{paper,updated}/deep/*.npz` — per-checkpoint
  Monte-Carlo FPS dumps:
  * `scores`: float16, shape `(K, N, C)` — **per-pass log-softmax**
    (log-probabilities, NOT raw logits), K = number of FPS draws (25),
    N = samples, C = 97 or 99.
  * `labels`: int64 ground truth; `ids`: sample identifiers.
  * Aggregation (`experiments/common/stats_lib.py::mc_aggregate`):
    `logsumexp(pass_logp[:K], b=1.0/K, axis=0)` — the log-mean-exp of the
    per-pass log-softmax (probability-space averaging).
  * Metrics (`experiments/common/metrics_lib.py::evaluate`): sklearn
    accuracy / balanced accuracy / macro-F1 with
    `f1_score(average="macro", zero_division=0)` — averaged over the labels
    **actually present in `y_true`** (88 of 97 on the paper test split,
    90 of 99 on the updated test split). Note: sklearn's default macro-F1
    also averages over classes that appear only in `y_pred`; on the updated
    validation split one such phantom class (id 72) exists, which is why
    `final_verification.py` passes `labels=sorted(set(y_true))` explicitly.
* `experiments/results/{paper,updated}/deep/*__tta25_{val,test}.npz` and
  `*__tta25_fpsrand_{val,test}.npz` — rotational-TTA dumps of the v3
  checkpoint, shape `(25, N, C)`: the 25 cube rotations, stored as **per-view
  log-softmax** (log-probabilities, NOT raw logits), exactly like the MC dumps,
  and aggregated by per-view **mean log-probability**
  (`review_round17_factorial.py::metrics`, `scores.mean(0)`); argmax and
  accuracy therefore equal those of the geometric mean of the per-view
  probabilities, and AURC is read on that geometric mean (the exponentiated
  averaged log-probability, a monotone confidence score) — the convention of
  Supplementary Table S13.
  `tta25` runs every view under the
  same seeded FPS draw (pass 0); `tta25_fpsrand` runs view *j* under seeded
  draw *j* (`tta_eval.py --fps perview`), i.e. the rotation-on /
  FPS-randomized cell of Supplementary Table S13.
* `experiments/results/{paper,updated}/tables/table78_fusion.csv` — the
  exact member weights and temperatures of every fusion panel (P7, P10, P11,
  Final). The Final panel is pre-registered and frozen: weights `[2,2,2]`,
  `tau_dzd = 0.5`, `tau_fpfh = 1.0`, identical on both versions; P7/P10/P11
  are validation-selected and therefore differ between versions.
* `experiments/results/{paper,updated}/deep/deep_analysis.json` — per-run
  metric curves (K = 1..25) for every deep member and split.
* `experiments/results/desc/`, `.../{paper,updated}/descriptors/` — 3DZD /
  FPFH / potential-feature caches for the classical members.
* `results/metrics_all_authors.csv` — the released per-author metric summary
  of the track (source of Supplementary Table S14, Block A, and of the reconciliation in
  Supplementary Table S4); `results/*/` — the released per-sample submission files of the
  external baselines, on the fixed class grid (Table 7 Block B).

## 5. Pipeline map

| Stage | Script(s) | Inputs | Outputs | In package? |
|---|---|---|---|---|
| A. Preprocess | `experiments/preprocess/build_pointclouds.py` | raw VTK meshes (`data_raw/`, not included) | `work/clouds/txt8/*_pc.npy` | code only; one illustrative cloud (`0_pc.npy`) is shipped for the graphical abstract |
| B. Descriptors | `experiments/descriptors/{dzd_build,fpfh,guerra_build}.py` | clouds from A | `experiments/results/desc/`, `.../descriptors/` | code + caches |
| C. Classical members | `experiments/methods/{dzd_c1,fpfh_c2,guerra_c3}.py` | B caches | member `.npz` | code + caches |
| D. Deep dumps | `experiments/methods/deep_dump.py` (+ RIConv++ code and checkpoints, third-party, not included) | checkpoints | `.../deep/*.npz` | code + caches |
| D′. Alternative partition | `make_strat_split.py` → `work/updated/csv/train_set_2_strat_s42.csv`; retrain with `newcode/train_v5.py --split_csv …` (training driver, not included — see §7), then dump with `deep_dump.py --split_csv …` | row-order train list | stratified split + retrained dumps (`riconv_large_v5_strat_s*`) | split CSV + dumps; the 250-epoch retraining itself needs a GPU |
| D″. Entry-disjoint controls | `make_entry_split.py` builds `work/updated/csv/train_set_2_entry_s42.csv`; `review_round19_entryscore.py` scores the released dumps on the 626 validation rows whose PDB entry is absent from training; retrain with `newcode/train_v5.py --split_csv …`, dump with `deep_dump.py --split_csv …`, then run `review_round19_entry.py` | released dumps + `train_set_2.csv`; entry split + retrained dumps | `experiments/results/review_round19_{entryscore,entry}.json`; Supplementary Table S11 Panels B–C | split CSV + dumps; the 250-epoch entry-disjoint retraining itself needs a GPU |
| E. Fusion panels | `experiments/methods/fusion_panel.py` | C + D npz, weight/tau tables | `.../fusion/`, `table78_fusion.csv` | code + caches |
| F. Manuscript tables | `experiments/methods/make_manuscript_tables_dual.py` | C–E caches | `experiments/results/manuscript_tables_dual.md` (+ CSVs) | **fully reproducible** |
| G. Figures / audit / verification | see §1 | same caches | `figures/*.png`, `number_map.json`, `verification_report.csv` | **fully reproducible** |

Stages F–G run from the shipped caches with no external data. Stages A–D
regenerate the caches themselves and require the SHREC 2025 track release
(raw meshes; the updated-version mapping is in
`results/corr_prot_id_testset.csv` and
`experiments/results/preprocess_{train,test}_meta.csv`).

## 6. Table / figure map (manuscript numbering)

Post-review layout: the main text is the single-thread FPS diagnosis/remedy;
the fusion study is Supplementary Section S1 and reproducibility/provenance is Supplementary Section S2.

| Manuscript item | Renderer / source |
|---|---|
| Table 1 (dataset-version differences) | in-text, from the release notes |
| Table 2 (set-abstraction stage configuration) | in-text, from the backbone definition |
| Tables 3–5 (deep members single-draw/MC-FPS, calibration, deterministic control) | `make_manuscript_tables_dual.py` |
| Table 6 (ModelNet40 cross-architecture audit) | `make_table6.py` (from the ModelNet40 per-sample caches; regenerated for this revision by `route_b_eval.py`, bit-identical to the first run — see `review_round17_modelnet.py` for the two-pass and ≥1-of-25 rates) |
| Table 7 (external baselines; Blocks B/C in the main text, Block A moved to Supplementary Table S14) | `make_table10.py` from top-level `results/` + `results/metrics_all_authors.csv` |
| Supplementary Tables S1–S3 (classical members, fusion panels, winner's-curse evidence) | `make_table78.py` / renderer, configs in `table78_fusion.csv` |
| Supplementary Table S4 (value-source reconciliation) | in-text, from `results/metrics_all_authors.csv` + per-sample recomputation |
| Supplementary Table S5 (bootstrap B = 500 vs B = 2,000) and Section 5.2 Holm correction | `review_round8_boot.py` → `review_round8_boot.json`; `_holm_B=2000` adjusts the four version × split macro-F1 contrasts |
| Supplementary Table S6 (draw-level ordering stability) | `review_round8_fragility.py` |
| Supplementary Table S7 (training-recipe ablation, incl. the v3 identity of Section 4.2) | `make_table9.py` → `table9_ablation.csv`, then `make_manuscript_tables_dual.py` (from per-sample caches) |
| Supplementary Table S8 (class-size groups) | `make_table17.py` from per-sample caches |
| Supplementary Table S9 (prevalence across six checkpoints) | `review_round17_prevalence.py` → `review_round17_prevalence.json` (from the six `seeded42_K25` dumps) |
| Supplementary Table S10 (K sweep, group variability, residual instability) | `review_round17_prevalence.py`; latency figures from `review_round17_latency.py` |
| Supplementary Table S11 (alternative-partition and entry-disjoint controls, Section 5.11) | Panel A: `review_round17_retrain.py` → `review_round17_retrain.json`; caches are `v5_s{1,2}__swa_model__*` (row-order split) and `riconv_large_v5_strat_s{1,2}__swa_model__*` (stratified split). Panel B: `review_round19_entryscore.py` → `review_round19_entryscore.json`, scoring the released dumps on the 626 validation rows whose entry is absent from training. Panel C: `review_round19_entry.py` → `review_round19_entry.json`, from `riconv_large_v5_entry_s{1,2}__swa_model__*{val,test}.npz` on `train_set_2_entry_s42.csv`; `make_table_s11.py` renders all three panels |
| Supplementary Table S12 (anytime stopping, aggregation rules, certificate; Section 5.12) | `review_round18_anytime.py` → `review_round18_anytime.json`, then `make_table_s12.py`; from the `seeded42_K25` caches of `v3_noSynth_s2`, `v5_s2` and the two stratified runs, no forward pass. Panel C's held-out check uses the passes after the stopping index of the same cache (a within-cache partition, not an independent replication); the order checks behind that premise are `review_round19_exchange.py` → `review_round19_exchange.json` |
| Supplementary Table S13 (rotation × FPS 2 × 2 at equal 25-pass cost; Section S9, moved from main-text §5.6) | `review_round17_factorial.py` → `review_round17_factorial.json` (the four cells, verified by `final_verification.py`; AURC convention in §4); `make_table_tta.py` renders the identity-vs-TTA summary quoted in §5.6 from the same caches |
| Supplementary Table S14 (track-report integer percentages, Block A; Section S10, moved from main-text Table 7) | from `results/metrics_all_authors.csv` (not regenerable per-sample; decision A5) |
| Figs. 1, 2 | `regenerate_figures.py` (from caches) — AURC = trapz(risk, coverage), no −0.5 offset; must equal Table 4 |
| Fig. 3 | `make_fig3_method_comparison.py` (from caches + `results/`) |
| Fig. S1 | `make_fig1_framework.py` (static diagram) |
| Fig. S2 | `regenerate_figures.py` (from Final-panel per-sample predictions) |

## 7. Known provenance limits (disclosed in manuscript Supplementary Section S2)

* The original compiled i8 Sobol helper and the predecessor fusion/analysis
  layer were not part of the released code; their substitutes
  (scipy Sobol, rebuilt descriptors) and consequences are documented in the
  manuscript (Supplementary Section S2) and in
  `experiments/results/reproducibility_checklist.md`.
* Block A integers of Supplementary Table S14 come from the released per-author metric
  summary (approximate, decision A5; not regenerable from per-sample files);
  Supplementary Table S4 reconciles it with our recomputation per method.
* The deep checkpoints and the third-party RIConv++ training code are not
  redistributed here; Stage D therefore cannot be run from this package
  alone, but every downstream number is reproducible from the shipped dumps.
  The RIConv++ training code is available from its authors' public release
  (see manuscript reference [2]); our checkpoints are available from the
  corresponding author on reasonable request.
* This anonymized snapshot mirrors the reviewed manuscript state; a public,
  DOI-minted repository will replace it upon acceptance.

## 8. One-command sanity check

```bash
cd repro_package
python3 experiments/methods/final_verification.py
# -> experiments/results/verification_report.csv : 433 rows, PASS=433, FAIL=0
```
