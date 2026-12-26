"""
Task 8 Master Aggregation & Statistical Audit Script

Reads ALL raw verified JSON outputs from Task 8 Priorities 1-4 and existing Stage-2 archives:
  - phase2_summary_10seed.json, phase2_w8_quant_10seed.json, phase2_permutation_tests_10seed.json
  - eval_stress10_{linear_152,compact_mlp,full_dna,single_tau}.json
  - eval_dropout10_{linear_152,compact_mlp,full_dna,single_tau,no_l2,ctrnn}.json
  - eval_heavy500_{baseball,bin_sorting}.json (Dual-tau teacher)
  - eval_stress_{heavy_mlp256,heavy_lstm128}.json (Dual-tau teacher)
  - eval_partial_obs_dropout.json (Dual-tau teacher heavy dropout)
  - task8_single_tau_heavy_eval.json (Priority 3: Single-tau teacher heavy baselines)
  - task8_arm_elf_all_compact.json (Priority 1a: ARM Cortex-M4F/M7 ELF sizes for all 5 families)
  - task8_dropout_nol2_and_linear_diag.json (Priority 4: No-L2 dropout & Linear-152 flip diagnosis)

Computes:
  1. Exact Tango (1998) paired score non-inferiority tests (delta = 5.0 pp, 4-way Holm) for
     all 10-seed V_val-selected compact controllers vs. BOTH Dual-tau-taught AND Single-tau-taught heavy baselines.
  2. Exact paired McNemar p-values comparing Dual-tau-taught vs. Single-tau-taught heavy baselines
     on n=500 Nom/DR, n=500 visual dropout (60-100 ms), and n=200 combined realistic physics.
  3. Exact paired McNemar p-values among 10-seed V_val-selected compact representatives.
  4. Saves presets/training_checkpoints/matched_stage2/task8_master_summary.json and prints
     a complete table-ready report.
"""
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S2 = ROOT / "presets" / "training_checkpoints" / "matched_stage2"
EV = S2 / "eval_shards"


def exact_mcnemar(va, vb):
    a, b = np.asarray(va, dtype=int), np.asarray(vb, dtype=int)
    b_only = int(np.sum((a == 1) & (b == 0)))
    c_only = int(np.sum((a == 0) & (b == 1)))
    m = b_only + c_only
    if m == 0:
        return {"b": 0, "c": 0, "diff_pp": 0.0, "p": 1.0}
    k = min(b_only, c_only)
    tot = sum(math.comb(m, i) * (0.5 ** m) for i in range(k + 1))
    return {"b": b_only, "c": c_only, "diff_pp": round((b_only - c_only) / len(a) * 100.0, 2), "p": min(1.0, 2.0 * tot)}


def tango_ni(va, vr, delta=0.05):
    a, r = np.asarray(va, dtype=int), np.asarray(vr, dtype=int)
    n = len(a)
    b = int(np.sum((a == 1) & (r == 0)))
    c = int(np.sum((a == 0) & (r == 1)))
    d = -delta
    A = 2.0 * n
    B = -b - c + (2.0 * n - b + c) * d
    C = -c * d * (1.0 - d)
    q = (math.sqrt(max(0.0, B * B - 4.0 * A * C)) - B) / (2.0 * A)
    var = n * max(1e-12, 2.0 * q + d * (1.0 - d))
    z = (b - c - n * d) / math.sqrt(var)
    p = 0.5 * math.erfc(z / math.sqrt(2.0))
    return {"diff_pp": round((b - c) / n * 100.0, 2), "b": b, "c": c, "z": round(z, 4), "p_raw": p}


def holm(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    prev = 0.0
    for r, i in enumerate(order):
        v = max(prev, min(1.0, (m - r) * ps[i]))
        adj[i] = v
        prev = v
    return adj


def main():
    s10 = json.loads((S2 / "phase2_summary_10seed.json").read_text())
    w8 = json.loads((S2 / "phase2_w8_quant_10seed.json").read_text())
    perm = json.loads((S2 / "phase2_permutation_tests_10seed.json").read_text())
    arm = json.loads((S2 / "task8_arm_elf_all_compact.json").read_text())
    st_heavy = json.loads((S2 / "task8_single_tau_heavy_eval.json").read_text())
    p4 = json.loads((S2 / "task8_dropout_nol2_and_linear_diag.json").read_text())
    old_drop = json.loads((S2 / "eval_partial_obs_dropout.json").read_text())

    hb_keys = ["Heavy_MLP256", "Heavy_LSTM128", "ACT_0ms", "Diffusion_0ms"]
    all_hb = ["Heavy_MLP256", "Heavy_LSTM128", "ACT_0ms", "ACT_4ms_CPU", "Diffusion_0ms", "Diffusion_14ms_CPU"]
    archs = ["linear_152", "single_tau", "full_dna", "no_l2", "ctrnn", "compact_mlp"]

    master = {
        "n_seeds": 10,
        "tango_ni_vs_dual_tau_heavy": {},
        "tango_ni_vs_single_tau_heavy": {},
        "teacher_comparison_heavy500": {},
        "teacher_comparison_dropout_and_phys": {},
        "compact_vs_compact_mcnemar": {},
    }

    for task in ["baseball", "bin_sorting"]:
        dt_h = json.loads((S2 / f"eval_heavy500_{task}.json").read_text())["models"]
        st_h = st_heavy["heavy500"][task]

        print(f"\n==================== {task.upper()}: HEAVY BASELINES (Dual-tau vs Single-tau Teacher, n=500) ====================")
        master["teacher_comparison_heavy500"][task] = {}
        for mk in all_hb:
            dn, dd = dt_h[mk]["nom"], dt_h[mk]["dr"]
            sn, sd = st_h[mk]["nom"], st_h[mk]["dr"]
            mn = exact_mcnemar(sn["passVec"], dn["passVec"])
            md = exact_mcnemar(sd["passVec"], dd["passVec"])
            master["teacher_comparison_heavy500"][task][mk] = {
                "dual_tau_teacher": {"nom": dn["pct"], "nom_E": dn["meanE"], "dr": dd["pct"], "dr_E": dd["meanE"]},
                "single_tau_teacher": {"nom": sn["pct"], "nom_E": sn["meanE"], "dr": sd["pct"], "dr_E": sd["meanE"]},
                "mcnemar_st_vs_dt_nom": mn, "mcnemar_st_vs_dt_dr": md
            }
            print(f"  {mk:18s} | Dual-tau Tchr: {dn['pct']:5.1f}%/{dd['pct']:5.1f}% | Single-tau Tchr: {sn['pct']:5.1f}%/{sd['pct']:5.1f}% | d={mn['diff_pp']:+5.1f}/{md['diff_pp']:+5.1f} pp (p={mn['p']:.2e}/{md['p']:.2e})")

        # Load passVec for 10-seed V_val-selected compact controllers
        c_vecs = {}
        for a in archs:
            sid = s10["tasks"][task]["compact"][a]["val_selected_10seed"]["seed"]
            ev = json.loads((EV / f"eval500_{task}_{a}_s{sid}.json").read_text())
            c_vecs[a] = (sid, ev["nom"]["passVec"], ev["dr"]["passVec"], ev["nom"]["pct"], ev["dr"]["pct"])

        master["tango_ni_vs_dual_tau_heavy"][task] = {}
        master["tango_ni_vs_single_tau_heavy"][task] = {}
        print(f"\n--- {task.upper()} TANGO 5-pp NON-INFERIORITY (10-seed V_val compact vs BOTH teachers, 4-way Holm) ---")
        for a in archs:
            sid, vn, vd, pn, pd = c_vecs[a]
            for label, src, bucket in [
                ("Dual-tauTchr", dt_h, master["tango_ni_vs_dual_tau_heavy"][task]),
                ("Single-tauTchr", st_h, master["tango_ni_vs_single_tau_heavy"][task]),
            ]:
                rn = [tango_ni(vn, src[hk]["nom"]["passVec"]) for hk in hb_keys]
                rd = [tango_ni(vd, src[hk]["dr"]["passVec"]) for hk in hb_keys]
                an = holm([x["p_raw"] for x in rn])
                ad = holm([x["p_raw"] for x in rd])
                bucket[a] = {"seed": sid, "nom": {}, "dr": {}, "max_p_holm_nom": round(max(an), 6), "max_p_holm_dr": round(max(ad), 6)}
                for i, hk in enumerate(hb_keys):
                    rn[i]["p_holm"] = round(an[i], 6); rd[i]["p_holm"] = round(ad[i], 6)
                    bucket[a]["nom"][hk] = rn[i]; bucket[a]["dr"][hk] = rd[i]
                print(f"  {a:11s} (s{sid:3d} {pn:5.1f}/{pd:5.1f}%) vs {label:14s} | max_p_holm Nom={max(an):.4f} ({'MET' if max(an)<0.05 else 'no '}) | DR={max(ad):.4f} ({'MET' if max(ad)<0.05 else 'no '})")

        # Key compact-vs-compact McNemar tests (Single-tau, Linear-152, Dual-tau)
        master["compact_vs_compact_mcnemar"][task] = {}
        for a1, a2 in [("single_tau", "full_dna"), ("linear_152", "full_dna"), ("linear_152", "single_tau"), ("no_l2", "full_dna")]:
            mn = exact_mcnemar(c_vecs[a1][1], c_vecs[a2][1])
            md = exact_mcnemar(c_vecs[a1][2], c_vecs[a2][2])
            master["compact_vs_compact_mcnemar"][task][f"{a1}_vs_{a2}"] = {"nom": mn, "dr": md}

    # Compare Dual-tau vs Single-tau teacher on Dropout (60-100ms) & Combined Realistic Physics & OOD Tiers
    print("\n==================== TEACHER COMPARISON: DROPOUT (n=500), REALISTIC PHYSICS (n=200), OOD TIERS ====================")
    for t_idx, t_key in [(1, "task1"), (2, "task2")]:
        master["teacher_comparison_dropout_and_phys"][t_key] = {}
        for hm in ["heavy_mlp256", "heavy_lstm128"]:
            dt_stress = json.loads((S2 / f"eval_stress_{hm}.json").read_text())
            dt_d60 = old_drop[t_key]["drop40_60to100ms"][hm]
            st_d60 = st_heavy["dropout500"][t_key]["drop40_60to100ms"][hm]
            m_d60 = exact_mcnemar(st_d60["passVec"], dt_d60["passVec"])
            dt_ph = dt_stress["physics"][t_key]["combined_realistic"]
            st_ph = st_heavy["physics200"][t_key]["combined_realistic"][hm]
            m_ph = exact_mcnemar(st_ph["passVec"], dt_ph["passVec"])
            entry = {
                "drop40_60to100ms": {"dual_tau_tchr": dt_d60["pct"], "single_tau_tchr": st_d60["pct"], "mcnemar": m_d60},
                "combined_realistic": {"dual_tau_tchr": dt_ph["pct"], "single_tau_tchr": st_ph["pct"], "mcnemar": m_ph},
            }
            if t_key == "task1":
                entry["ood_tiers_dual_tau_tchr"] = [dt_stress["tiersT1"][k]["pct"] for k in ["T1_Nominal", "T2_FastCurve", "T3_HighSpeed", "T4_Extreme", "T5_Limit"]]
                entry["ood_tiers_single_tau_tchr"] = [st_heavy["tiersT1"][hm][k]["pct"] for k in ["T1_Nominal", "T2_FastCurve", "T3_HighSpeed", "T4_Extreme", "T5_Limit"]]
            master["teacher_comparison_dropout_and_phys"][t_key][hm] = entry
            print(f"  {t_key} {hm:13s} | Drop60-100: DT={dt_d60['pct']}% -> ST={st_d60['pct']}% (p={m_d60['p']:.2e}) | CombPhys: DT={dt_ph['pct']}% -> ST={st_ph['pct']}% (p={m_ph['p']:.2e})")
            if t_key == "task1":
                print(f"    OOD Tiers: DT={entry['ood_tiers_dual_tau_tchr']} | ST={entry['ood_tiers_single_tau_tchr']}")

    out_path = S2 / "task8_master_summary.json"
    out_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
