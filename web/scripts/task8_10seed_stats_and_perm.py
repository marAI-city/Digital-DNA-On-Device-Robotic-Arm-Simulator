"""
Task 8 Priority 2 Analysis:
  1. Aggregates all 120 frozen Stage-2 runs (6 architectures x 10 independent seeds x 2 tasks)
     evaluated on untouched fresh n=500 test suites (70001..70500 / 80001..80500).
  2. Computes exact 10-seed means, sample SDs (N-1), convergence counts (>=50% Nom),
     V_val-only selected representative per architecture (ZERO test peeking!),
     and exact 10-seed W8A32 quantisation audit across all 4 quantised families (80 runs).
  3. Computes EXACT two-sided 10-vs-10 permutation tests of mean differences across ALL
     C(20, 10) = 184,756 partitions (60 pairwise tests: 15 pairs x 2 tasks x 2 regimes),
     plus 15-pair Holm-Bonferroni correction!
  4. Saves non-destructively to:
       presets/training_checkpoints/matched_stage2/phase2_summary_10seed.json
       presets/training_checkpoints/matched_stage2/phase2_w8_quant_10seed.json
       presets/training_checkpoints/matched_stage2/phase2_permutation_tests_10seed.json
"""
import itertools
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S2_DIR = ROOT / "presets" / "training_checkpoints" / "matched_stage2"
CKPT_DIR = S2_DIR / "checkpoints"
EVAL_DIR = S2_DIR / "eval_shards"

TASKS = ["baseball", "bin_sorting"]
ARCHS = ["linear_152", "compact_mlp", "ctrnn", "full_dna", "no_l2", "single_tau"]
QUANT_ARCHS = ["linear_152", "single_tau", "full_dna", "no_l2"]
SEEDS_10 = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]
SEEDS_5 = [101, 202, 303, 404, 505]


def mean_sd(vals):
    a = np.asarray(vals, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1))


def exact_mcnemar_p(vec_a, vec_b):
    a = np.asarray(vec_a, dtype=int)
    b = np.asarray(vec_b, dtype=int)
    b_only = int(np.sum((a == 1) & (b == 0)))
    c_only = int(np.sum((a == 0) & (b == 1)))
    m = b_only + c_only
    if m == 0:
        return 1.0, b_only, c_only
    k = min(b_only, c_only)
    # Exact two-sided binomial p-value with p=0.5
    tot = 0.0
    for i in range(k + 1):
        tot += math.comb(m, i) * (0.5 ** m)
    return min(1.0, 2.0 * tot), b_only, c_only


def tango_ni(vec_test, vec_ref, delta=0.05):
    """Exact Tango (1998) paired score non-inferiority test (H0: p_test - p_ref <= -delta)."""
    a = np.asarray(vec_test, dtype=int)
    r = np.asarray(vec_ref, dtype=int)
    n = len(a)
    b = int(np.sum((a == 1) & (r == 0)))
    c = int(np.sum((a == 0) & (r == 1)))
    d = -delta
    A = 2.0 * n
    B = -b - c + (2.0 * n - b + c) * d
    C = -c * d * (1.0 - d)
    disc = max(0.0, B * B - 4.0 * A * C)
    q = (math.sqrt(disc) - B) / (2.0 * A)
    var = n * max(1e-12, 2.0 * q + d * (1.0 - d))
    z = (b - c - n * d) / math.sqrt(var)
    p = 0.5 * math.erfc(z / math.sqrt(2.0))
    return {"diff_pp": round((b - c) / n * 100.0, 2), "b": b, "c": c, "z": round(z, 4), "p_raw": p}


def holm_adjust(p_list):
    m = len(p_list)
    order = sorted(range(m), key=lambda i: p_list[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_list[idx])
        val = max(prev, val)
        adj[idx] = val
        prev = val
    return adj


def max_weight_of_ckpt(ckpt):
    arch = ckpt["arch"]
    if arch in ("full_dna", "single_tau", "no_l2"):
        w = ckpt["genome"]["weights"]
        arr = w["W_phys"] + w["W_mem"] + w["W_elig"] + w["W_out"]
        return float(max(abs(x) for x in arr))
    elif arch == "linear_152":
        return float(max(abs(x) for x in ckpt["rawVec"][:144]))
    return 0.0


def build_exact_perm_mask_10v10():
    """Precompute C(20, 10) = 184,756 subset indices once (~150 ms in NumPy)."""
    combos = list(itertools.combinations(range(20), 10))
    idx = np.array(combos, dtype=np.int32)  # shape (184756, 10)
    return idx


def exact_perm_10v10(x, y, idx_mat):
    pooled = np.concatenate([np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)])
    total = pooled.sum()
    obs_diff = float(np.mean(x) - np.mean(y))
    sum_a = pooled[idx_mat].sum(axis=1)
    diffs = (sum_a / 10.0) - ((total - sum_a) / 10.0)
    ge = int(np.sum(np.abs(diffs) >= abs(obs_diff) - 1e-12))
    return obs_diff, ge, len(idx_mat), ge / len(idx_mat)


def main():
    summary = {"protocol": "10-seed matched Stage-2 (5,520 rollouts/run, V_val-only selection, n=500 fresh test)", "seeds": SEEDS_10, "tasks": {}}
    w8_summary = {"seeds": SEEDS_10, "baseball": {}, "bin_sorting": {}}

    for task in TASKS:
        heavy = json.loads((S2_DIR / f"eval_heavy500_{task}.json").read_text(encoding="utf-8"))
        t_out = {"compact": {}, "heavy_dual_tau_teacher": {}}
        for mk, mv in heavy["models"].items():
            t_out["heavy_dual_tau_teacher"][mk] = {
                "nom_pct": mv["nom"]["pct"], "nom_ci": mv["nom"]["ci"], "nom_E": mv["nom"]["meanE"],
                "dr_pct": mv["dr"]["pct"], "dr_ci": mv["dr"]["ci"], "dr_E": mv["dr"]["meanE"],
            }

        print(f"\n================ {task.upper()} (n=10 seeds, fresh n=500 test) ================")
        for arch in ARCHS:
            per_seed = []
            for s in SEEDS_10:
                ev = json.loads((EVAL_DIR / f"eval500_{task}_{arch}_s{s}.json").read_text(encoding="utf-8"))
                ck = json.loads((CKPT_DIR / f"s2_{task}_{arch}_s{s}.json").read_text(encoding="utf-8"))
                rec = {
                    "seed": s,
                    "val40": ev["stage2Val40"],
                    "valNom20": ev["stage2ValNom20"],
                    "valMod20": ev["stage2ValMod20"],
                    "valScore": ev["stage2ValScore"],
                    "nom_pct": ev["nom"]["pct"],
                    "nom_ci": ev["nom"]["ci"],
                    "nom_E": ev["nom"]["meanE"],
                    "dr_pct": ev["dr"]["pct"],
                    "dr_ci": ev["dr"]["ci"],
                    "dr_E": ev["dr"]["meanE"],
                    "passVec_nom": ev["nom"]["passVec"],
                    "passVec_dr": ev["dr"]["passVec"],
                    "maxW": round(max_weight_of_ckpt(ck), 4),
                }
                if ev.get("w8Nom"):
                    rec["w8_nom_pct"] = ev["w8Nom"]["pct"]
                    rec["w8_dr_pct"] = ev["w8Dr"]["pct"]
                    rec["w8_nom_E"] = ev["w8Nom"]["meanE"]
                    rec["w8_dr_E"] = ev["w8Dr"]["meanE"]
                    rec["w8_passVec_nom"] = ev["w8Nom"]["passVec"]
                    rec["w8_passVec_dr"] = ev["w8Dr"]["passVec"]
                per_seed.append(rec)

            # Strictly V_val-only selection across ALL 10 seeds (and also record 5-seed winner for comparison)
            val_sel_10 = max(per_seed, key=lambda r: (r["val40"], r["valScore"]))
            val_sel_5 = max([r for r in per_seed if r["seed"] in SEEDS_5], key=lambda r: (r["val40"], r["valScore"]))
            changed = val_sel_10["seed"] != val_sel_5["seed"]

            nom_m, nom_sd = mean_sd([r["nom_pct"] for r in per_seed])
            dr_m, dr_sd = mean_sd([r["dr_pct"] for r in per_seed])
            conv = sum(1 for r in per_seed if r["nom_pct"] >= 50.0)
            conv_nom_vals = [r["nom_pct"] for r in per_seed if r["nom_pct"] >= 50.0]

            # Tango NI vs Dual-tau-taught 0 ms heavy baselines (MLP-256, LSTM-128, ACT-0ms, Diff-0ms)
            hb_keys = ["Heavy_MLP256", "Heavy_LSTM128", "ACT_0ms", "Diffusion_0ms"]
            tango_nom, tango_dr = {}, {}
            p_nom_raw, p_dr_raw = [], []
            for hk in hb_keys:
                tn = tango_ni(val_sel_10["passVec_nom"], heavy["models"][hk]["nom"]["passVec"])
                td = tango_ni(val_sel_10["passVec_dr"], heavy["models"][hk]["dr"]["passVec"])
                tango_nom[hk] = tn; tango_dr[hk] = td
                p_nom_raw.append(tn["p_raw"]); p_dr_raw.append(td["p_raw"])
            p_nom_adj = holm_adjust(p_nom_raw)
            p_dr_adj = holm_adjust(p_dr_raw)
            for idx, hk in enumerate(hb_keys):
                tango_nom[hk]["p_holm"] = round(p_nom_adj[idx], 6)
                tango_dr[hk]["p_holm"] = round(p_dr_adj[idx], 6)

            t_out["compact"][arch] = {
                "n_seeds": 10,
                "converged_ge50": conv,
                "nom_mean": round(nom_m, 2), "nom_sd_n1": round(nom_sd, 2),
                "dr_mean": round(dr_m, 2), "dr_sd_n1": round(dr_sd, 2),
                "converged_only_nom_mean": round(float(np.mean(conv_nom_vals)), 2) if conv_nom_vals else 0.0,
                "val_selected_10seed": {k: v for k, v in val_sel_10.items() if not k.startswith("passVec") and not k.startswith("w8_passVec")},
                "val_selected_5seed_id": val_sel_5["seed"],
                "val_winner_changed_5_to_10": changed,
                "tango_ni_vs_dual_tau_heavy": {"nom": tango_nom, "dr": tango_dr},
                "per_seed": [{k: v for k, v in r.items() if not k.startswith("passVec") and not k.startswith("w8_passVec")} for r in per_seed],
            }

            print(
                f"  {arch:12s} | conv={conv:2d}/10 | 10s Mean={nom_m:5.1f}+/-{nom_sd:4.1f}% Nom, {dr_m:5.1f}+/-{dr_sd:4.1f}% DR | "
                f"V_val10=s{val_sel_10['seed']} (V={val_sel_10['val40']}/40, {'NEW!' if changed else 'same'}): "
                f"Nom={val_sel_10['nom_pct']:5.1f}% ({val_sel_10['nom_E']:5.1f}J) DR={val_sel_10['dr_pct']:5.1f}% ({val_sel_10['dr_E']:5.1f}J)"
            )

            if arch in QUANT_ARCHS:
                mw_m, mw_sd = mean_sd([r["maxW"] for r in per_seed])
                w8n_m, w8n_sd = mean_sd([r["w8_nom_pct"] for r in per_seed])
                w8d_m, w8d_sd = mean_sd([r["w8_dr_pct"] for r in per_seed])
                dn_shifts = [r["w8_nom_pct"] - r["nom_pct"] for r in per_seed]
                dd_shifts = [r["w8_dr_pct"] - r["dr_pct"] for r in per_seed]
                w8_summary[task][arch] = {
                    "n_seeds": 10,
                    "maxW_mean": round(mw_m, 2), "maxW_sd_n1": round(mw_sd, 2),
                    "fp64_nom_mean": round(nom_m, 2), "fp64_dr_mean": round(dr_m, 2),
                    "w8_nom_mean": round(w8n_m, 2), "w8_dr_mean": round(w8d_m, 2),
                    "delta_nom_pp": round(w8n_m - nom_m, 2), "delta_dr_pp": round(w8d_m - dr_m, 2),
                    "val10_seed": val_sel_10["seed"],
                    "val10_fp64_nom": val_sel_10["nom_pct"], "val10_fp64_dr": val_sel_10["dr_pct"],
                    "val10_w8_nom": val_sel_10["w8_nom_pct"], "val10_w8_dr": val_sel_10["w8_dr_pct"],
                    "val10_delta_nom_pp": round(val_sel_10["w8_nom_pct"] - val_sel_10["nom_pct"], 2),
                    "val10_delta_dr_pp": round(val_sel_10["w8_dr_pct"] - val_sel_10["dr_pct"], 2),
                    "max_abs_indiv_shift_nom_pp": round(max(abs(x) for x in dn_shifts), 2),
                    "max_abs_indiv_shift_dr_pp": round(max(abs(x) for x in dd_shifts), 2),
                }

        summary["tasks"][task] = t_out

    # Exact 10-vs-10 Permutation Tests across all C(20, 10) = 184,756 partitions!
    print("\n================ EXACT 10-vs-10 PERMUTATION TESTS (C(20,10) = 184,756 partitions) ================")
    idx_mat = build_exact_perm_mask_10v10()
    perm_out = {"n_seeds_per_group": 10, "n_partitions": int(len(idx_mat)), "min_possible_p": round(2.0 / len(idx_mat), 8), "tests": {}}
    all_p = []
    for task in TASKS:
        perm_out["tests"][task] = {}
        for reg_key, field in [("nom", "nom_pct"), ("dr", "dr_pct")]:
            pairs_res = []
            raw_ps = []
            for a1, a2 in itertools.combinations(ARCHS, 2):
                v1 = [r[field] for r in summary["tasks"][task]["compact"][a1]["per_seed"]]
                v2 = [r[field] for r in summary["tasks"][task]["compact"][a2]["per_seed"]]
                diff, ge, tot, p = exact_perm_10v10(v1, v2, idx_mat)
                pairs_res.append({"pair": f"{a1} vs {a2}", "a1": a1, "a2": a2, "diff_pp": round(diff, 2), "count_ge": ge, "p_exact": round(p, 6)})
                raw_ps.append(p)
            adjs = holm_adjust(raw_ps)
            for i, rec in enumerate(pairs_res):
                rec["p_holm15"] = round(adjs[i], 6)
                all_p.append((rec["p_exact"], rec["p_holm15"], task, reg_key, rec["pair"], rec["diff_pp"], rec["count_ge"]))
            perm_out["tests"][task][reg_key] = pairs_res

    all_p.sort(key=lambda x: x[0])
    n_unadj = sum(1 for x in all_p if x[0] < 0.05)
    n_holm = sum(1 for x in all_p if x[1] < 0.05)
    perm_out["summary"] = {
        "total_tests": len(all_p),
        "n_p_lt_005_unadjusted": n_unadj,
        "n_p_lt_005_holm15": n_holm,
        "top5_smallest_p": [
            {"task": x[2], "regime": x[3], "pair": x[4], "diff_pp": x[5], "p_exact": x[0], "p_holm15": x[1], "count_ge": x[6]}
            for x in all_p[:5]
        ]
    }
    print(f"Total tests: {len(all_p)} | Unadjusted p<0.05: {n_unadj} | Holm-15 p<0.05: {n_holm}")
    for x in all_p[:8]:
        print(f"  {x[2]:11s} {x[3]:3s} | {x[4]:28s} | diff={x[5]:+6.2f} pp | p_exact={x[0]:.6f} | p_holm15={x[1]:.6f}")

    print("\n================ 10-SEED W8A32 QUANTISATION SUMMARY ================")
    for task in TASKS:
        for arch in QUANT_ARCHS:
            q = w8_summary[task][arch]
            print(
                f"  {task:11s} {arch:11s} | maxW={q['maxW_mean']:.2f}+/-{q['maxW_sd_n1']:.2f} | "
                f"10s Mean dNom={q['delta_nom_pp']:+.2f} dDR={q['delta_dr_pp']:+.2f} pp | "
                f"Val10(s{q['val10_seed']}) FP64={q['val10_fp64_nom']}/{q['val10_fp64_dr']}% -> W8={q['val10_w8_nom']}/{q['val10_w8_dr']}% "
                f"(d={q['val10_delta_nom_pp']:+.1f}/{q['val10_delta_dr_pp']:+.1f} pp)"
            )

    (S2_DIR / "phase2_summary_10seed.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (S2_DIR / "phase2_w8_quant_10seed.json").write_text(json.dumps(w8_summary, indent=2), encoding="utf-8")
    (S2_DIR / "phase2_permutation_tests_10seed.json").write_text(json.dumps(perm_out, indent=2), encoding="utf-8")
    print("\n[SAVED] phase2_summary_10seed.json, phase2_w8_quant_10seed.json, phase2_permutation_tests_10seed.json")


if __name__ == "__main__":
    main()
