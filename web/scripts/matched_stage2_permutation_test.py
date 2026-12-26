"""
Exact Two-Sided Seed-Level Permutation Tests (5 vs. 5 Training Seeds, C(10,5) = 252 Partitions)
Computes exact permutation p-values for all 15 unordered pairs of the 6 compact architectures
across 2 tasks (baseball, bin_sorting) x 2 regimes (Nominal, Severe DR) = 60 tests,
reading directly from presets/training_checkpoints/matched_stage2/phase2_summary_and_stats.json.
"""
import itertools
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S2 = ROOT / "presets" / "training_checkpoints" / "matched_stage2"
SRC = S2 / "phase2_summary_and_stats.json"
OUT = S2 / "phase2_permutation_tests.json"

ARCHS = ["linear_152", "compact_mlp", "ctrnn", "full_dna", "no_l2", "single_tau"]


def exact_perm_test_two_sided(x, y):
    """Exact two-sided permutation test of |mean(x) - mean(y)| over all C(nx+ny, nx) partitions."""
    combined = list(x) + list(y)
    nx = len(x)
    n_tot = len(combined)
    obs = abs(float(np.mean(x)) - float(np.mean(y)))
    total_sum = sum(combined)
    ge_count = 0
    n_perms = 0
    for idx in itertools.combinations(range(n_tot), nx):
        sx = sum(combined[i] for i in idx)
        sy = total_sum - sx
        diff = abs((sx / nx) - (sy / (n_tot - nx)))
        if diff >= obs - 1e-12:
            ge_count += 1
        n_perms += 1
    p = ge_count / n_perms
    return {
        "mean_a": round(float(np.mean(x)), 3),
        "mean_b": round(float(np.mean(y)), 3),
        "diff_pp": round(float(np.mean(x) - np.mean(y)), 3),
        "n_partitions": n_perms,
        "ge_count": ge_count,
        "p_exact": round(p, 6),
    }


def holm_adjust(pvals):
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda t: t[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_i] = round(running_max, 6)
    return adj


def main():
    data = json.loads(SRC.read_text(encoding="utf-8"))
    results = {"n_seeds_per_arch": 5, "n_partitions": 252, "total_tests": 60, "tasks": {}}
    all_tests = []

    for task in ["baseball", "bin_sorting"]:
        results["tasks"][task] = {}
        for regime, key in [("nom", "nom_pct"), ("dr", "dr_pct")]:
            pair_list = []
            raw_ps = []
            for a, b in itertools.combinations(ARCHS, 2):
                xa = [s[key] for s in data["tasks"][task]["compact"][a]["per_seed"]]
                xb = [s[key] for s in data["tasks"][task]["compact"][b]["per_seed"]]
                res = exact_perm_test_two_sided(xa, xb)
                entry = {"arch_a": a, "arch_b": b, "vals_a": xa, "vals_b": xb, **res}
                pair_list.append(entry)
                raw_ps.append(res["p_exact"])
            holm_15 = holm_adjust(raw_ps)
            for e, h in zip(pair_list, holm_15):
                e["p_holm_15"] = h
                all_tests.append({"task": task, "regime": regime, **e})
            results["tasks"][task][regime] = pair_list

    # Global 60-test Holm adjustment as well
    holm_60 = holm_adjust([t["p_exact"] for t in all_tests])
    for t, h60 in zip(all_tests, holm_60):
        t["p_holm_60"] = h60

    min_test = min(all_tests, key=lambda t: t["p_exact"])
    results["summary"] = {
        "min_p_exact": min_test["p_exact"],
        "min_p_case": f"{min_test['task']} {min_test['regime']}: {min_test['arch_a']} vs {min_test['arch_b']} (diff={min_test['diff_pp']} pp, {min_test['ge_count']}/252)",
        "n_p_lt_005_unadjusted": sum(1 for t in all_tests if t["p_exact"] < 0.05),
        "n_p_lt_005_holm15": sum(1 for t in all_tests if t["p_holm_15"] < 0.05),
    }

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== EXACT 5-VS-5 SEED-LEVEL PERMUTATION TESTS (C(10,5) = 252) ===")
    print(f"Total tests: {len(all_tests)} | Min unadjusted p: {results['summary']['min_p_exact']} ({results['summary']['min_p_case']})")
    print(f"Count p < 0.05 (unadjusted): {results['summary']['n_p_lt_005_unadjusted']} | (Holm-15): {results['summary']['n_p_lt_005_holm15']}")
    print("\nTop 10 smallest p-values across all 60 tests:")
    for t in sorted(all_tests, key=lambda r: r["p_exact"])[:10]:
        print(f"  {t['task']:11s} {t['regime']:3s} | {t['arch_a']:11s} vs {t['arch_b']:11s} | diff={t['diff_pp']:+6.2f} pp | ge={t['ge_count']:3d}/252 | p={t['p_exact']:.6f} | p_holm15={t['p_holm_15']:.4f}")
    print("\nSpecific sanity checks:")
    for t in all_tests:
        if (t["task"] == "baseball" and t["regime"] == "nom" and {t["arch_a"], t["arch_b"]} == {"linear_152", "full_dna"}) or \
           (t["task"] == "bin_sorting" and t["regime"] == "nom" and {t["arch_a"], t["arch_b"]} == {"compact_mlp", "no_l2"}) or \
           (t["task"] == "baseball" and t["regime"] == "nom" and {t["arch_a"], t["arch_b"]} == {"linear_152", "single_tau"}):
            print(f"  {t['task']:11s} {t['regime']:3s} | {t['arch_a']:11s} vs {t['arch_b']:11s} | diff={t['diff_pp']:+6.2f} pp | ge={t['ge_count']:3d}/252 | p={t['p_exact']:.6f}")
    print(f"\nSaved to: {OUT}")


if __name__ == "__main__":
    main()
