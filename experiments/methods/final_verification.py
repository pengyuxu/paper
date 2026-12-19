"""Final independent verification — direct sklearn on .npz caches.

Pipeline:
    npz(scores log-softmax, labels)
        → mc_aggregate (log-mean-exp over K passes)
        → eval_logp (sklearn: acc, bal, macro-F1 with auto-discovered labels)

Expected values come from:
    - deep_json/cv (renderer's ground-truth source) for deep models
    - table78_fusion.csv for fusion panels (P7/P11/Final)
    - fused_logp() from renderer to cross-check fusion recomputation
    - manuscript_stats.json for the rho descriptor overlaps
    - review_round17_factorial.json for Table 7 (4 cells x 4 metrics, plus
      the cell-4 vs cell-2 agreement fields)
    - review_round17_retrain.json for Section 5.11 (8 run x split units)
    - review_round19_entry.json for Section 5.11 (4 entry-disjoint units)
    - review_round18_anytime.json for Section 5.12 (fixed-K and anytime
      macro-F1, the s=7 certificate, two of the six aggregation rules)

Output: verification_report.csv  (paper/updated, expected vs computed, PASS/FAIL)
"""
import sys, os, json, ast, warnings
sys.path.insert(0, os.path.dirname(__file__) + '/../..')
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true",
                        category=UserWarning)

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from scipy.special import logsumexp

RESULTS = "experiments/results"
OUT_CSV = f"{RESULTS}/verification_report.csv"
NC = {"paper": 97, "updated": 99}
VERS = ("paper", "updated")

# ── core transforms ────────────────────────────────────────────────────────────
def mc_aggregate(pass_logp, K=None):
    if K is None: K = pass_logp.shape[0]
    return logsumexp(pass_logp[:K], b=1.0/K, axis=0)

def eval_logp(logp, y):
    """Macro-F1 uses ONLY labels present in y_true — matches deep_analysis.json.
    sklearn default auto-discovers from y_true∪y_pred, which differs when y_pred
    predicts a class absent from y_true (updated val has pred class 72 not in true)."""
    p = np.exp(logp)
    pred = p.argmax(-1)
    labels_true_only = sorted(set(y.tolist()))
    return {
        "acc": accuracy_score(y, pred),
        "bal": balanced_accuracy_score(y, pred),
        "mac": f1_score(y, pred, average="macro", zero_division=0,
                        labels=labels_true_only),
    }

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return d["scores"].astype(np.float64), d["labels"]

def deep_json(v):
    return json.load(open(f"{RESULTS}/{v}/deep/deep_analysis.json"))

def cv(e, sp, K):
    return e["splits"][sp]["curve"][str(K)]

def find_entry(v, run, ckpt, K=25):
    d = deep_json(v)
    return [x for x in d if x["run"] == run and x["K"] == K and x["ckpt"] == ckpt][0]

# ── result collector ──────────────────────────────────────────────────────────
results = []
def add(label, v, sp, kind, metric, expected, computed, tol=1e-4):
    ok = abs(expected - computed) < tol
    results.append({
        "label": label, "version": v, "split": sp, "kind": kind, "metric": metric,
        "expected": round(float(expected), 6),
        "computed": round(float(computed), 6),
        "diff": round(abs(float(expected) - float(computed)), 6),
        "PASS": "✓" if ok else "FAIL!",
    })

print("=" * 70)
print("  FINAL INDEPENDENT VERIFICATION")
print("  Pipeline: npz → mc_aggregate → sklearn.metrics")
print("=" * 70)

# ── 1. Deep models from .npz vs deep_analysis.json ────────────────────────────
deep_specs = [
    # (label, run, ckpt, K)
    ("v3 single",       "v3_noSynth_s2", "best_model", 1),
    ("v3 K25",          "v3_noSynth_s2", "best_model", 25),
    ("v5 s2-SWA single", "v5_s2",         "swa_model",   1),
    ("v5 s2-SWA K25",   "v5_s2",         "swa_model",   25),
    ("v5 s1-best K25",  "v5_s1",         "best_model",  25),
]

# npz filename map: {run_ckpt_K25}
npz_map = {
    ("v3_noSynth_s2", "best_model"): "v3_noSynth_s2__best_model__seeded42",
    ("v5_s2", "swa_model"):          "v5_s2__swa_model__seeded42",
    ("v5_s1", "best_model"):         "v5_s1__best_model__seeded42",
}

print("\n── 1. Deep model verification (.npz vs deep_analysis.json) ──")
for label, run, ckpt, K in deep_specs:
    npz_tag = npz_map[(run, ckpt)]
    for v in VERS:
        for sp in ("val", "test"):
            npz_path = f"{RESULTS}/{v}/deep/{npz_tag}_K25_{sp}.npz"
            if not os.path.exists(npz_path):
                print(f"  ⚠️ SKIP {label} {v} {sp} — no npz at {npz_path}")
                continue
            S, y = load_npz(npz_path)
            logp = mc_aggregate(S, K=K)
            m = eval_logp(logp, y)
            e = find_entry(v, run, ckpt, K=25)
            exp = cv(e, sp, K)
            ne = np.unique(y).size
            print(f"  {label:18s} {v:7s} {sp:4s} K={K:2d} "
                  f"N={len(y)} seen={ne}/{NC[v]} | "
                  f"acc {m['acc']:.4f} (exp {exp['acc']:.4f}) "
                  f"bal {m['bal']:.4f} (exp {exp['bal']:.4f}) "
                  f"mac {m['mac']:.4f} (exp {exp['mac']:.4f})")
            for met in ("acc", "bal", "mac"):
                add(label, v, sp, "deep_K%d" % K, met, exp[met], m[met])

# ── 2. Fusion panels: table78 CSV vs fused_logp recomputation ─────────────────
from experiments.methods.make_manuscript_tables_dual import fused_logp

t78_c = {v: pd.read_csv(f"{RESULTS}/{v}/tables/table78_fusion.csv") for v in VERS}

print("\n── 2. Fusion panels (P7/P11/Final) — CSV vs fused_logp ──")
for v in VERS:
    for pan in ("p7", "p11", "final"):
        for sp in ("val", "test"):
            sel = {"p7": "onse", "p11": "argmax", "final": "fixed"}[pan]
            row = t78_c[v][(t78_c[v].panel == pan) &
                           (t78_c[v].selection == sel)].iloc[0]
            e_acc, e_bal, e_mac = row[f"{sp}_acc"], row[f"{sp}_bal"], row[f"{sp}_mac"]
            try:
                logp, y = fused_logp(v, sp, pan)
                m = eval_logp(logp, y)
                src = "fused_logp"
            except Exception as ex:
                print(f"  ⚠️ fused_logp failed {v} {pan} {sp}: {ex}")
                m = {"acc": np.nan, "bal": np.nan, "mac": np.nan}
                src = "FAIL"
            d_acc = abs(e_acc - m["acc"])
            d_bal = abs(e_bal - m["bal"])
            d_mac = abs(e_mac - m["mac"])
            ok = "✓✓✓" if (d_acc<1e-3 and d_bal<1e-3 and d_mac<1e-3) else "DIFF"
            print(f"  {pan:5s} {v:7s} {sp:4s} [{src}] | "
                  f"exp  acc={e_acc:.4f} bal={e_bal:.4f} mac={e_mac:.4f}")
            print(f"           ours acc={m['acc']:.4f} bal={m['bal']:.4f} mac={m['mac']:.4f} "
                  f"| d_acc={d_acc:.5f} d_bal={d_bal:.5f} d_mac={d_mac:.5f} {ok}")
            for met, e_c, m_c in (("acc", e_acc, m["acc"]),
                                  ("bal", e_bal, m["bal"]),
                                  ("mac", e_mac, m["mac"])):
                add(f"{pan} {sp}", v, sp, "fusion", met, e_c, m_c, tol=1e-3)

# ── 3. Panel-level params: weights & taus must match table78 ──────────────────
print("\n── 3. Fusion panel weights / taus from table78_fusion.csv ──")
for v in VERS:
    print(f"  [{v}]")
    for pan in ("p7", "p11", "final"):
        row = t78_c[v][t78_c[v].panel == pan].iloc[0]
        w = ast.literal_eval(row["weights"])
        print(f"    {pan:5s} w={w}  τ_dzd={row['tau_dzd']} τ_fpfh={row['tau_fpfh']}  "
              f"#members={sum(1 for x in w if x>0)}")

# ── 4. ρ overlaps ─────────────────────────────────────────────────────────────
from experiments.methods.make_manuscript_tables_dual import rho_overlaps
stats = json.load(open(f"{RESULTS}/manuscript_stats.json"))
print("\n── 4. ρ overlaps (recomputed vs manuscript_stats.json) ──")
for v in VERS:
    rhos = rho_overlaps(v)
    exp_rho = stats[v]["rho"]
    print(f"  {v}: {rhos}")
    for k, val in rhos.items():
        add(f"rho_{k}", v, "-", "rho", k, exp_rho[k], val)

# ── 5. Table 7: rotation x FPS 2x2 factorial ─────────────────────────────────
def aurc_conf(conf, pred, y):
    """AURC on a confidence score; invariant to any monotone rescaling."""
    order = np.argsort(-conf)
    c = (pred[order] == y[order]).astype(np.float64)
    n = len(c)
    risk = 1.0 - np.cumsum(c) / np.arange(1, n + 1)
    return float(risk.mean())

def mac_of(pred, y):
    return f1_score(y, pred, average="macro", zero_division=0,
                    labels=sorted(set(y.tolist())))

fact = json.load(open(f"{RESULTS}/review_round17_factorial.json"))
RUN17 = fact["run"]
FACT_CELLS = {
    "rot_off_fps_fixed":  "seeded42_K25",   # pass 0 only
    "rot_off_fps_free":   "seeded42_K25",
    "rot_on_fps_fixed":   "tta25",
    "rot_on_fps_free":    "tta25_fpsrand",
}
print("\n── 5. Table 7: rotation x FPS factorial "
      "(npz vs review_round17_factorial.json) ──")
for v in VERS:
    for sp in ("val", "test"):
        exp_cells = fact["cells"][f"{v}_{sp}"]
        for cell, tag in FACT_CELLS.items():
            path = f"{RESULTS}/{v}/deep/{RUN17}__{tag}_{sp}.npz"
            if not os.path.exists(path):
                print(f"  ⚠️ SKIP {cell} {v} {sp} — no {tag} npz")
                continue
            S, y = load_npz(path)
            if cell == "rot_off_fps_fixed":
                S = S[0:1]
            mix = S.mean(0)                    # mean log-probability (Table 7)
            pred = mix.argmax(1)
            m = eval_logp(mix, y)
            m["aurc"] = aurc_conf(mix.max(1), pred, y)
            e = exp_cells[cell]
            print(f"  {cell:18s} {v:7s} {sp:4s} | "
                  f"acc {m['acc']:.4f}/{e['acc']:.4f} "
                  f"mac {m['mac']:.4f}/{e['f1_macro']:.4f} "
                  f"aurc {m['aurc']:.4f}/{e['aurc']:.4f}")
            for met, ev, mv in (("acc", e["acc"], m["acc"]),
                                ("bal", e["bal_acc"], m["bal"]),
                                ("mac", e["f1_macro"], m["mac"]),
                                ("aurc", e["aurc"], m["aurc"])):
                add(f"{cell} {sp}", v, sp, "factorial", met, ev, mv)
        # cell 4 vs cell 2: identical predictions, distance in averaged log-prob
        d_path = f"{RESULTS}/{v}/deep/{RUN17}__seeded42_K25_{sp}.npz"
        r_path = f"{RESULTS}/{v}/deep/{RUN17}__tta25_fpsrand_{sp}.npz"
        if os.path.exists(d_path) and os.path.exists(r_path):
            deep, _ = load_npz(d_path)
            tta_r, _ = load_npz(r_path)
            m_id, m_ro = deep.mean(0), tta_r.mean(0)
            same = m_id.argmax(1) == m_ro.argmax(1)
            per_pass = float(np.mean([
                (tta_r[j].argmax(1) == deep[j].argmax(1)).mean()
                for j in range(deep.shape[0])]))
            got = {
                "same_pred_fraction": float(same.mean()),
                "n_disagree": int((~same).sum()),
                "mean_abs_logit_diff": float(np.abs(m_id - m_ro).mean()),
                "max_abs_logit_diff": float(np.abs(m_id - m_ro).max()),
                "per_pass_same_pred_mean": per_pass,
            }
            e = exp_cells["fps_free_rotation_vs_identity"]
            print(f"  {'rot4-vs-rot2':18s} {v:7s} {sp:4s} | "
                  f"disagree {got['n_disagree']}/{e['n_disagree']} "
                  f"mean|d| {got['mean_abs_logit_diff']:.2e}/"
                  f"{e['mean_abs_logit_diff']:.2e} "
                  f"per-pass {got['per_pass_same_pred_mean']:.6f}/"
                  f"{e['per_pass_same_pred_mean']:.6f}")
            for k, ev in e.items():
                # max|Δ| is a single f16 entry at log-prob magnitude ~10, where
                # the f16 spacing is 2^-10 ≈ 1e-2 (f16 mean vs f64 here); the
                # mean|Δ| (reported in the paper) agrees to 1e-6. Not substance.
                tol = 1e-2 if k == "max_abs_logit_diff" else 1e-4
                add(f"rot4-vs-rot2 {sp}", v, sp, "factorial_x", k, ev,
                    got[k], tol=tol)

# ── 6. Section 5.11: retrained checkpoints on the alternative partition ──────
rt = json.load(open(f"{RESULTS}/review_round17_retrain.json"))
r19 = json.load(open(f"{RESULTS}/review_round19_entry.json"))
assert not r19["missing"], f"missing entry-disjoint caches: {r19['missing']}"
for label, rec in r19["runs"].items():
    if rec["partition"] == "entry_disjoint":
        rt["runs"][label] = rec
print("\n── 6. Section 5.11: alternative and entry-disjoint retraining "
      "(npz vs review_round17_retrain.json / review_round19_entry.json) ──")
for label, rec in sorted(rt["runs"].items()):
    run, ckpt = rec["run"], rec["ckpt"]
    for sp in ("val", "test"):
        path = f"{RESULTS}/updated/deep/{run}__{ckpt}__seeded42_K25_{sp}.npz"
        if not os.path.exists(path):
            print(f"  ⚠️ SKIP {label} {sp} — no npz")
            continue
        S, y = load_npz(path)
        p = np.exp(S - S.max(2, keepdims=True))     # softmax per pass
        p /= p.sum(2, keepdims=True)
        preds = S.argmax(2)
        single_mac = np.array([mac_of(preds[k], y) for k in range(S.shape[0])])
        single_aurc = np.array([aurc_conf(p[k].max(1), preds[k], y)
                                for k in range(S.shape[0])])
        mix = p.mean(0)                              # probability-space mixture
        k25_pred = mix.argmax(1)
        K = preds.shape[0]
        pair = float(np.mean([(preds[a] != preds[b]).mean()
                              for a in range(K) for b in range(a + 1, K)]))
        got = {
            "n": int(len(y)),
            "single_macro_f1_mean": float(single_mac.mean()),
            "single_macro_f1_sd": float(single_mac.std(ddof=1)),
            "single_macro_f1_min": float(single_mac.min()),
            "single_macro_f1_max": float(single_mac.max()),
            "single_acc_mean": float((preds == y[None, :]).mean()),
            "k25_macro_f1": mac_of(k25_pred, y),
            "k25_acc": float((k25_pred == y).mean()),
            "k25_minus_single_mean":
                mac_of(k25_pred, y) - float(single_mac.mean()),
            "pairwise_disagreement": pair,
            "single_aurc_mean": float(single_aurc.mean()),
            "k25_aurc": aurc_conf(mix.max(1), k25_pred, y),
        }
        d0p = f"{RESULTS}/updated/deep/{run}__{ckpt}__first42_K1_{sp}.npz"
        if os.path.exists(d0p):
            D, yd = load_npz(d0p)
            s0 = D[0] if D.ndim == 3 else D
            dm = eval_logp(s0, yd)
            got["d0"] = {"acc": dm["acc"], "macro_f1": dm["mac"]}
        e = rec[sp]
        print(f"  {label:32s} {sp:4s} | "
              f"single {got['single_macro_f1_mean']:.4f}±"
              f"{got['single_macro_f1_sd']:.4f} "
              f"K25 {got['k25_macro_f1']:.4f} "
              f"d {got['k25_minus_single_mean']:+.4f} "
              f"pair {got['pairwise_disagreement']:.4f} "
              f"aurc {got['single_aurc_mean']:.4f}->{got['k25_aurc']:.4f}")
        for key in ("n", "single_macro_f1_mean", "single_macro_f1_sd",
                    "single_macro_f1_min", "single_macro_f1_max",
                    "single_acc_mean", "k25_macro_f1", "k25_acc",
                    "k25_minus_single_mean", "pairwise_disagreement",
                    "single_aurc_mean", "k25_aurc"):
            add(f"{label} {sp}", "updated", sp, "retrain", key, e[key], got[key])
        if "d0" in e and "d0" in got:
            add(f"{label} {sp}", "updated", sp, "retrain", "d0_acc",
                e["d0"]["acc"], got["d0"]["acc"])
            add(f"{label} {sp}", "updated", sp, "retrain", "d0_mac",
                e["d0"]["macro_f1"], got["d0"]["macro_f1"])

# ── 7. Section 5.12: anytime stopping, certificates, aggregation rules ───────
r18 = json.load(open(f"{RESULTS}/review_round18_anytime.json"))
R18_RUN, R18_CKPT, R18_CAP = "v3_noSynth_s2", "best_model", 25


def anytime_stop_index(S, s, cap=R18_CAP):
    """Per-sample stop index: first k >= s whose last s labels agree, else cap.

    Deliberately a per-sample reference implementation, independent of the
    vectorised mask arithmetic in review_round18_anytime.py."""
    lab = S[:cap].argmax(2)
    n = lab.shape[1]
    stop = np.full(n, cap, dtype=np.int64)
    for i in range(n):
        for k in range(s, cap + 1):
            w = lab[k - s:k, i]
            if w.min() == w.max():
                stop[i] = k
                break
    return stop


def mix_first(prob, stop):
    """Probability mixture over the first stop[n] passes of sample n."""
    cs = np.cumsum(prob, axis=0)
    return cs[stop - 1, np.arange(len(stop))] / stop[:, None]


def acc_mac(pred, y):
    labels = sorted(set(y.tolist()))
    return (float((pred == y).mean()),
            float(f1_score(y, pred, average="macro", zero_division=0,
                           labels=labels)))


print("\n── 7. Section 5.12: anytime MC-FPS "
      "(npz vs review_round18_anytime.json) ──")
for v in VERS:
    for sp in ("val", "test"):
        jr = r18["runs"]["%s__%s" % (R18_RUN, R18_CKPT)][v][sp]
        S, y = load_npz(f"{RESULTS}/{v}/deep/"
                        f"{R18_RUN}__{R18_CKPT}__seeded42_K25_{sp}.npz")
        prob = np.exp(S)
        prob /= prob.sum(-1, keepdims=True)
        pred25 = prob.mean(0).argmax(1)

        for K in (8, 25):
            _, mac_k = acc_mac(prob[:K].mean(0).argmax(1), y)
            add(f"fixed K={K} {sp}", v, sp, "anytime", "mac",
                jr["fixed_k"][str(K)]["mac"], mac_k)

        for s in (5, 7, 10):
            stop = anytime_stop_index(S, s)
            pred = mix_first(prob, stop).argmax(1)
            acc, mac = acc_mac(pred, y)
            agree = float((pred == pred25).mean())
            e = jr["anytime"][str(s)]
            print(f"  anytime s={s:2d} {v:7s} {sp:4s} | "
                  f"meanK {stop.mean():.4f}/{e['mean_k']:.4f} "
                  f"mac {mac:.4f}/{e['mac']:.4f} "
                  f"agree {agree:.4f}/{e['agree_with_k25']:.4f}")
            add(f"anytime s={s} {sp}", v, sp, "anytime", "mean_k",
                e["mean_k"], float(stop.mean()))
            add(f"anytime s={s} {sp}", v, sp, "anytime", "mac", e["mac"], mac)
            add(f"anytime s={s} {sp}", v, sp, "anytime", "acc", e["acc"], acc)
            add(f"anytime s={s} {sp}", v, sp, "anytime", "agree_with_k25",
                e["agree_with_k25"], agree)

        # two aggregation rules re-derived here; the other four need the
        # Weiszfeld / reweighting loops of review_round18_anytime.py
        _, mac_lp = acc_mac(S.mean(0).argmax(1), y)
        lab = S.argmax(2)
        votes = np.zeros((len(y), S.shape[2]))
        for k in range(lab.shape[0]):
            votes[np.arange(len(y)), lab[k]] += 1.0
        _, mac_mv = acc_mac(votes.argmax(1), y)
        add(f"agg log-prob mean {sp}", v, sp, "anytime_agg", "mac",
            jr["aggregation"]["log_prob_mean"]["mac"], mac_lp)
        add(f"agg majority vote {sp}", v, sp, "anytime_agg", "mac",
            jr["aggregation"]["majority_vote"]["mac"], mac_mv)

        # certificate at s = 7: coverage and the held-out disagreement
        s = 7
        stop = anytime_stop_index(S, s)
        cert = stop < R18_CAP
        pred = mix_first(prob, stop).argmax(1)
        obs, n_pairs = 0.0, 0
        for i in range(R18_CAP):
            mask = cert & (i >= stop)
            if mask.any():
                obs += float((lab[i][mask] != pred[mask]).sum())
                n_pairs += int(mask.sum())
        e = jr["certificate"][str(s)]
        add(f"cert s={s} {sp}", v, sp, "anytime_cert", "frac_certified",
            e["frac_certified"], float(cert.mean()))
        add(f"cert s={s} {sp}", v, sp, "anytime_cert", "heldout_disagree",
            e["heldout_disagree"], obs / n_pairs)

# analytic constant of the certificate, checked once
add("cert s=7 bound", "paper", "-", "anytime_cert", "cp_upper",
    r18["runs"]["%s__%s" % (R18_RUN, R18_CKPT)]["paper"]["val"]["certificate"]["7"]["cp_upper"],
    1.0 - 0.05 ** (1.0 / 7), tol=1e-9)

# ── 8. Summary ────────────────────────────────────────────────────────────────
df = pd.DataFrame(results)
df.to_csv(OUT_CSV, index=False)

pass_cnt = (df["PASS"] == "✓").sum()
fail_cnt = (df["PASS"] == "FAIL!").sum()

print("\n" + "=" * 70)
print(f"  SUMMARY  —  {len(df)} rows,  PASS={pass_cnt},  FAIL={fail_cnt}")
print("=" * 70)
if fail_cnt:
    print("\nFAILED rows:")
    bad = df[df["PASS"] == "FAIL!"]
    print(bad.to_string())
else:
    print("  ✅ ALL CHECKS PASSED  ✅")
print(f"\nReport → {OUT_CSV}")
