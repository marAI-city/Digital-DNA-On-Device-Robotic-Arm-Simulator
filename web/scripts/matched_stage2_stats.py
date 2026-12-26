"""
Phase 2 Matched Stage-2 Statistical Aggregator & Decision Table Generator.
Reads all frozen n=500 evaluation shards, heavy500 logs, stress sweeps, and
partial-observability visual dropout logs from presets/training_checkpoints/matched_stage2/
and computes:
  1. Primary 5-seed architecture comparison: Mean +/- Sample SD (N-1), all 5 seeds,
     # converged seeds (>= 50% Nominal), plus secondary V_val-selected accuracy.
  2. Exact Tango (1998) paired score non-inferiority tests (Delta = 5.0 pp, alpha = 0.05)
     with 4-way Holm-Bonferroni correction across the 4 primary 0 ms heavy baselines on n=500.
  3. Exact two-sided paired McNemar tests comparing V_val-selected architectures across:
     Nominal, Severe DR, Realistic Physics (n=200), Latency (n=200), 5-Tier Stress (n=100),
     Dense Clutter (K=2..10), and Partial-Observability Visual Dropout (n=500).
Saves presets/training_checkpoints/matched_stage2/phase2_summary_and_stats.json.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S2 = ROOT / "presets" / "training_checkpoints" / "matched_stage2"
SHARDS = S2 / "eval_shards"

ARCHS = ["linear_152", "compact_mlp", "full_dna", "single_tau", "no_l2", "ctrnn"]
SEEDS = [101, 202, 303, 404, 505]
TASKS = ["baseball", "bin_sorting"]


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def sample_sd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def exact_mcnemar(pv1, pv2):
    assert len(pv1) == len(pv2)
    b = sum(1 for x, y in zip(pv1, pv2) if x and not y)
    c = sum(1 for x, y in zip(pv1, pv2) if not x and y)
    m = b + c
    if m == 0:
        return b, c, 1.0
    k = min(b, c)
    # Use log-sum for large m to avoid overflow
    log2m = m * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        lc = math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1)
        tail += math.exp(lc - log2m)
    return b, c, min(1.0, 2.0 * tail)


def tango_score_z(b, c, n, d):
    A = 2.0 * n
    B = -(b + c) + (2.0 * n - b + c) * d
    C = -c * d * (1.0 - d)
    disc = max(0.0, B * B - 4.0 * A * C)
    q = (math.sqrt(disc) - B) / (2.0 * A)
    denom_sq = n * (2.0 * q + d * (1.0 - d))
    if denom_sq <= 1e-18:
        return float("inf") if (b - c - n * d) > 0 else float("-inf")
    return (b - c - n * d) / math.sqrt(denom_sq)


def tango_ni(pv_a, pv_b, delta=0.05):
    n = len(pv_a)
    b = sum(1 for x, y in zip(pv_a, pv_b) if x and not y)
    c = sum(1 for x, y in zip(pv_a, pv_b) if not x and y)
    z = tango_score_z(b, c, n, -delta)
    p_ni = 1.0 - norm_cdf(z)
    z_crit = 1.6448536269514722
    lo, hi = -0.999999, 0.999999
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if tango_score_z(b, c, n, mid) > z_crit:
            lo = mid
        else:
            hi = mid
    d_lo = 0.5 * (lo + hi)
    _, _, p_mcn = exact_mcnemar(pv_a, pv_b)
    return {
        "n": n,
        "a_pct": round(100.0 * sum(pv_a) / n, 2),
        "b_pct": round(100.0 * sum(pv_b) / n, 2),
        "diff_pp": round(100.0 * (sum(pv_a) - sum(pv_b)) / n, 2),
        "b_only": b,
        "c_only": c,
        "tango_z": round(z, 4),
        "tango_p_ni": round(p_ni, 6),
        "score_lower95_pp": round(100.0 * d_lo, 2),
        "mcnemar_p": round(p_mcn, 6),
    }


def holm_adjust(pdict):
    items = sorted(pdict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, rmax = {}, 0.0
    for i, (k, p) in enumerate(items):
        rmax = max(rmax, min(1.0, (m - i) * p))
        adj[k] = round(rmax, 6)
    return adj


def main():
    summary = {"n_fresh": 500, "tasks": {}, "tango_ni_vs_heavy": {}, "stress": {}, "dropout": {}}

    # 1. Aggregate 60 compact500 shards + heavy500
    selected_pv = {"baseball": {}, "bin_sorting": {}}
    for task in TASKS:
        heavy = load(S2 / f"eval_heavy500_{task}.json")
        t_out = {"compact": {}, "heavy": {}}
        for mk, md in heavy["models"].items():
            t_out["heavy"][mk] = {
                "nom_pct": md["nom"]["pct"], "nom_ci": md["nom"]["ci"], "nom_E": md["nom"]["meanE"],
                "dr_pct": md["dr"]["pct"], "dr_ci": md["dr"]["ci"], "dr_E": md["dr"]["meanE"],
            }
        for arch in ARCHS:
            rows = [load(SHARDS / f"eval500_{task}_{arch}_s{s}.json") for s in SEEDS]
            # V_val-only selection (max stage2Val40, tie-break stage2ValScore)
            best = max(rows, key=lambda r: (r["stage2Val40"], r["stage2ValScore"]))
            nom_xs = [r["nom"]["pct"] for r in rows]
            dr_xs = [r["dr"]["pct"] for r in rows]
            en_xs = [r["nom"]["meanE"] for r in rows]
            ed_xs = [r["dr"]["meanE"] for r in rows]
            conv = sum(1 for x in nom_xs if x >= 50.0)
            rec = {
                "nom_mean": round(mean(nom_xs), 2),
                "nom_sd_n1": round(sample_sd(nom_xs), 2),
                "dr_mean": round(mean(dr_xs), 2),
                "dr_sd_n1": round(sample_sd(dr_xs), 2),
                "converged_ge50": conv,
                "per_seed": [
                    {
                        "seed": r["trainSeed"], "val40": r["stage2Val40"], "valScore": r["stage2ValScore"],
                        "nom_pct": r["nom"]["pct"], "dr_pct": r["dr"]["pct"],
                        "nom_E": r["nom"]["meanE"], "dr_E": r["dr"]["meanE"],
                        "w8_nom_pct": r["w8Nom"]["pct"] if r.get("w8Nom") else None,
                        "w8_dr_pct": r["w8Dr"]["pct"] if r.get("w8Dr") else None,
                    }
                    for r in rows
                ],
                "val_selected": {
                    "seed": best["trainSeed"], "val40": best["stage2Val40"],
                    "nom_pct": best["nom"]["pct"], "nom_ci": best["nom"]["ci"], "nom_E": best["nom"]["meanE"],
                    "dr_pct": best["dr"]["pct"], "dr_ci": best["dr"]["ci"], "dr_E": best["dr"]["meanE"],
                    "w8_nom_pct": best["w8Nom"]["pct"] if best.get("w8Nom") else None,
                    "w8_dr_pct": best["w8Dr"]["pct"] if best.get("w8Dr") else None,
                },
                "e_nom_mean": round(mean(en_xs), 2),
                "e_dr_mean": round(mean(ed_xs), 2),
            }
            t_out["compact"][arch] = rec
            selected_pv[task][arch] = {"nom": best["nom"]["passVec"], "dr": best["dr"]["passVec"]}

        # Direct paired McNemar vs full_dna (V_val-selected) on n=500
        t_out["paired_vs_full_dna"] = {}
        for arch in ARCHS:
            if arch == "full_dna":
                continue
            bn, cn, pn = exact_mcnemar(selected_pv[task]["full_dna"]["nom"], selected_pv[task][arch]["nom"])
            bd, cd, pd = exact_mcnemar(selected_pv[task]["full_dna"]["dr"], selected_pv[task][arch]["dr"])
            t_out["paired_vs_full_dna"][arch] = {
                "nom_b": bn, "nom_c": cn, "nom_p": round(pn, 6),
                "dr_b": bd, "dr_c": cd, "dr_p": round(pd, 6),
            }

        # Tango NI of V_val-selected full_dna & linear_152 against heavy baselines on n=500
        prim4 = ["Heavy_MLP256", "Heavy_LSTM128", "ACT_0ms", "Diffusion_0ms"]
        all_h = ["Heavy_MLP256", "Heavy_LSTM128", "ACT_0ms", "ACT_4ms_CPU", "Diffusion_0ms", "Diffusion_14ms_CPU"]
        summary["tango_ni_vs_heavy"][task] = {}
        for ref_arch in ["full_dna", "linear_152", "single_tau", "compact_mlp"]:
            summary["tango_ni_vs_heavy"][task][ref_arch] = {}
            for reg in ["nom", "dr"]:
                res = {m: tango_ni(selected_pv[task][ref_arch][reg], heavy["models"][m][reg]["passVec"], 0.05) for m in all_h}
                h_ni = holm_adjust({m: res[m]["tango_p_ni"] for m in prim4})
                h_mc = holm_adjust({m: res[m]["mcnemar_p"] for m in prim4})
                for m in prim4:
                    res[m]["tango_p_ni_holm4"] = h_ni[m]
                    res[m]["mcnemar_p_holm4"] = h_mc[m]
                summary["tango_ni_vs_heavy"][task][ref_arch][reg] = res

        summary["tasks"][task] = t_out

    # 2. Stress summaries
    for a in ["linear_152", "compact_mlp", "full_dna", "single_tau", "heavy_mlp256", "heavy_lstm128"]:
        sp = S2 / f"eval_stress_{a}.json"
        if not sp.exists():
            continue
        sd = load(sp)
        summary["stress"][a] = {
            "selectedSeeds": sd.get("selectedSeeds"),
            "phys_combined_t1": sd["physics"]["task1"]["combined_realistic"]["pct"],
            "phys_combined_t2": sd["physics"]["task2"]["combined_realistic"]["pct"],
            "phys_mu08_t1": sd["physics"]["task1"]["mu_0.8"]["pct"],
            "phys_mu08_t2": sd["physics"]["task2"]["mu_0.8"]["pct"],
            "lat_fifo_t1": {k: v["pct"] for k, v in sd["latency"]["task1"].items()},
            "lat_fifo_t2": {k: v["pct"] for k, v in sd["latency"]["task2"].items()},
            "lat_zoh_t1": {k: v["pct"] for k, v in sd["latencyDirectZoh"]["task1"].items()},
            "tiers_t1": {k: v["pct"] for k, v in sd["tiersT1"].items()},
            "clutter_ss_strict": {k: v["pct"] for k, v in sd["clutterSingleShot"].items()},
            "clutter_retry_prim": {k: v["pct"] for k, v in sd["clutterRetryOnly"].items()},
            "clutter_retry_strict": {k: v["strictPct"] for k, v in sd["clutterRetryOnly"].items()},
        }

    # 3. Partial-observability dropout summary + paired McNemar vs linear_152 & compact_mlp
    dp = S2 / "eval_partial_obs_dropout.json"
    if dp.exists():
        dd = load(dp)
        d_out = {"n": dd["n"], "selectedMeta": dd["selectedMeta"], "task1": {}, "task2": {}}
        for tk in ["task1", "task2"]:
            for cid in dd["conditions"]:
                c_rec = {}
                for nm, v in dd[tk][cid].items():
                    c_rec[nm] = {"pct": v["pct"], "ci": v["ci"], "meanE": v["meanE"]}
                # Paired McNemar of full_dna vs linear_152, compact_mlp, single_tau
                p_vs = {}
                for comp in ["linear_152", "compact_mlp", "single_tau", "ctrnn", "heavy_lstm128"]:
                    b, c, p = exact_mcnemar(dd[tk][cid]["full_dna"]["passVec"], dd[tk][cid][comp]["passVec"])
                    p_vs[comp] = {"b_dna_only": b, "c_comp_only": c, "p": round(p, 6)}
                c_rec["mcnemar_full_dna_vs"] = p_vs
                d_out[tk][cid] = c_rec
        summary["dropout"] = d_out

    out_path = S2 / "phase2_summary_and_stats.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Pretty print complete Phase 2 decision tables
    print("\n================ PHASE 2: MATCHED STAGE-2 5-SEED RESULTS (FRESH n=500) ================")
    for task in TASKS:
        print(f"\n--- {task.upper()} (Fresh n=500) ---")
        print(f"{'Arch':14s} | {'Nom Mean+-SD':13s} | {'DR Mean+-SD':13s} | {'Conv':4s} | {'Vval-Sel (N/DR)':16s} | {'E_Nom/E_DR':13s} | {'5 Seeds (Nom)'}")
        for arch in ARCHS:
            r = summary["tasks"][task]["compact"][arch]
            vs = r["val_selected"]
            seeds_s = ",".join(f"{x['nom_pct']:.0f}" for x in r["per_seed"])
            print(f"{arch:14s} | {r['nom_mean']:5.1f}+-{r['nom_sd_n1']:5.1f} | {r['dr_mean']:5.1f}+-{r['dr_sd_n1']:5.1f} | {r['converged_ge50']}/5  | {vs['nom_pct']:5.1f}%/{vs['dr_pct']:5.1f}% (s{vs['seed']}) | {vs['nom_E']:5.1f}/{vs['dr_E']:5.1f}J | [{seeds_s}]")
        print("  Heavy & Control Baselines (n=500):")
        for mk, mv in summary["tasks"][task]["heavy"].items():
            print(f"    {mk:20s}: Nom={mv['nom_pct']:5.1f}% ({mv['nom_E']:5.1f}J) | DR={mv['dr_pct']:5.1f}% ({mv['dr_E']:5.1f}J)")

    if summary["dropout"]:
        print("\n================ PHASE 2.4: PARTIAL-OBSERVABILITY VISUAL DROPOUT (FRESH n=500) ================")
        for tk in ["task1", "task2"]:
            print(f"\n--- {tk.upper()} ---")
            for cid, rec in summary["dropout"][tk].items():
                line = f"  {cid:22s}: " + " | ".join(f"{k}={rec[k]['pct']:.1f}%" for k in ["linear_152", "compact_mlp", "single_tau", "full_dna", "ctrnn", "heavy_lstm128"] if k in rec)
                p_lin = rec["mcnemar_full_dna_vs"]["linear_152"]["p"]
                p_mlp = rec["mcnemar_full_dna_vs"]["compact_mlp"]["p"]
                print(f"{line}  [DNA vs Lin p={p_lin:.4g}, vs cMLP p={p_mlp:.4g}]")

    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
