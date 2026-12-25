"""
JCDE Digital DNA Benchmark Suite — P2 Complete Statistical Audit Aggregator
Reads all Digital DNA Benchmark Suite JSON results and computes:
  1. Unbiased Sample SD (N - 1 denominator) for all 5-seed P0-2 / P1-1 distributions
  2. 95% Wilson CIs (clearly labeled without 'exact')
  3. Pre-registered Delta = 5.0 pp paired non-inferiority tests
     (DNA_R1 vs. Heavy MLP-256, Heavy LSTM-128, ACT-0ms, Diffusion-0ms)
  4. Two-sided exact McNemar & exact Fisher tests with explicit Holm-Bonferroni correction per test family
Saves presets/training_checkpoints/benchmark_suite/p2_statistical_audit.json.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_suite_stats import (
    mean, sample_sd, wilson_ci_95, exact_mcnemar_two_sided, exact_fisher_two_sided,
    paired_non_inferiority, holm_bonferroni, PRE_REGISTERED_NI_MARGIN_PP
)

ROOT = Path(r"C:\AgentWork\papers\261218_JCDE_DigitalDNA_RoboticArm")
REV_DIR = ROOT / "presets" / "training_checkpoints" / "benchmark_suite"


def msd(xs):
    return {"mean": round(mean(xs), 2), "sd_n_minus_1": round(sample_sd(xs), 2), "n": len(xs)}


def main():
    out = {
        "preRegisteredNonInferiorityMarginPct": PRE_REGISTERED_NI_MARGIN_PP,
        "alphaOneSidedNI": 0.05,
        "alphaTwoSidedDiff": 0.05,
        "p0_5seed_distributions": {},
        "pareto_non_inferiority_and_mcnemar": {},
        "clutter_p1_4_comparisons": {}
    }

    # 1. P0-2 + P1-1 5-seed unbiased sample SD (N-1)
    p0_path = REV_DIR / "p0_common_trainer_summary.json"
    if p0_path.exists():
        p0 = json.loads(p0_path.read_text(encoding="utf-8"))
        for task, td in p0.get("tasks", {}).items():
            out["p0_5seed_distributions"][task] = {}
            for arch, info in td.get("architectures", {}).items():
                runs = info.get("perSeed", [])
                nom_vals = [r["testNomPct"] for r in runs]
                dr_vals = [r["testDrPct"] for r in runs]
                e_nom = [r["testNomE"] for r in runs]
                e_dr = [r["testDrE"] for r in runs]
                out["p0_5seed_distributions"][task][arch] = {
                    "nSeeds": len(runs),
                    "nomMeanSd": msd(nom_vals),
                    "drMeanSd": msd(dr_vals),
                    "eNomMeanSd": msd(e_nom),
                    "eDrMeanSd": msd(e_dr),
                    "perSeedNom": nom_vals,
                    "perSeedDr": dr_vals,
                    "valSelectedSeed": info.get("valSelectedSeed"),
                    "valSelectedTestNomPct": info.get("valSelectedTestNomPct"),
                    "valSelectedTestDrPct": info.get("valSelectedTestDrPct")
                }

    # 2. Main Pareto Paired McNemar + Pre-Registered Delta=5.0pp Non-Inferiority + Holm-Bonferroni
    partA_path = REV_DIR / "eval_partA_main_pareto.json"
    if partA_path.exists():
        partA = json.loads(partA_path.read_text(encoding="utf-8"))
        for task in ["task1", "task2"]:
            out["pareto_non_inferiority_and_mcnemar"][task] = {}
            dna = partA[task]["DNA_R1_FP64"]
            for reg in ["nom", "dr"]:
                dna_v = dna[reg]["passVec"]
                compare_names = [
                    "Heavy_MLP256", "Heavy_LSTM128", "ACT_0ms", "ACT_4ms_CPU",
                    "Diffusion_0ms", "Diffusion_14ms_CPU", "FSM_Tuned",
                    "DNA_R1_PostHocSingleTau", "DNA_R1_W8A32"
                ]
                rows = {}
                for h in compare_names:
                    if h not in partA[task]:
                        continue
                    hv = partA[task][h][reg]["passVec"]
                    ni = paired_non_inferiority(dna_v, hv, margin_pp=PRE_REGISTERED_NI_MARGIN_PP)
                    rows[h] = {
                        "dnaPct": dna[reg]["pct"],
                        "otherPct": partA[task][h][reg]["pct"],
                        "nonInferiority_5pp": ni
                    }
                # Explicit Holm-Bonferroni family across the 4 primary converged heavy references (0ms)
                prim_keys = [k for k in ["Heavy_MLP256", "Heavy_LSTM128", "ACT_0ms", "Diffusion_0ms"] if k in rows]
                hb_mc = holm_bonferroni({k: rows[k]["nonInferiority_5pp"]["p_mcnemar_two_sided"] for k in prim_keys})
                hb_ni = holm_bonferroni({k: rows[k]["nonInferiority_5pp"]["p_non_inferiority"] for k in prim_keys})
                for k in prim_keys:
                    rows[k]["nonInferiority_5pp"]["p_mcnemar_holm_4heavy"] = hb_mc[k]
                    rows[k]["nonInferiority_5pp"]["p_ni_holm_4heavy"] = hb_ni[k]
                    rows[k]["nonInferiority_5pp"]["nonInferior_holm"] = hb_ni[k] < 0.05
                out["pareto_non_inferiority_and_mcnemar"][task][reg] = rows

    # 3. P1-4 Clutter Retry-Only vs 1-Gene vs 2-Gene (paired McNemar + Holm across K={2,4,6,8,10})
    partD_path = REV_DIR / "eval_partD_clutter.json"
    if partD_path.exists():
        partD = json.loads(partD_path.read_text(encoding="utf-8"))
        mp = partD.get("multiPass", {})
        ks = ["K2", "K4", "K6", "K8", "K10"]
        for pair_name, a_key, b_key in [
            ("1Gene_vs_RetryOnly", "DNA_1Gene_912B", "DNA_RetryOnly_NoClear"),
            ("2Gene_vs_RetryOnly", "DNA_2Gene_1824B", "DNA_RetryOnly_NoClear"),
            ("1Gene_vs_2Gene", "DNA_1Gene_912B", "DNA_2Gene_1824B"),
            ("2Gene_FP64_vs_W8A32", "DNA_2Gene_1824B", "DNA_2Gene_W8A32")
        ]:
            raw_p = {}
            per_k = {}
            for k in ks:
                if k not in mp or a_key not in mp[k] or b_key not in mp[k]:
                    continue
                p_prim = exact_mcnemar_two_sided(mp[k][a_key]["passVec"], mp[k][b_key]["passVec"])
                p_strict = exact_mcnemar_two_sided(mp[k][a_key]["strictVec"], mp[k][b_key]["strictVec"])
                per_k[k] = {
                    "aPrimary": mp[k][a_key]["pct"], "bPrimary": mp[k][b_key]["pct"], "pMcNemarPrimary": round(p_prim, 6),
                    "aStrict": mp[k][a_key]["strictPct"], "bStrict": mp[k][b_key]["strictPct"], "pMcNemarStrict": round(p_strict, 6)
                }
                raw_p[k] = p_prim
            hb = holm_bonferroni(raw_p)
            for k, adj in hb.items():
                per_k[k]["pMcNemarPrimary_holm_5K"] = adj
            out["clutter_p1_4_comparisons"][pair_name] = per_k

    out_path = REV_DIR / "p2_statistical_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
