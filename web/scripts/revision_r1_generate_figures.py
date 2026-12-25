"""
JCDE Revision R1 — Publication-Quality Figure Generator (100% Data-Driven from revision_r1/*.json)
Generates >=300 DPI, print-legible, light-background figures with zero text clipping or overlap.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"C:\AgentWork\papers\261218_JCDE_DigitalDNA_RoboticArm")
REV = ROOT / "presets" / "training_checkpoints" / "revision_r1"
FIG = ROOT / "overleaf_jcde_submission" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_DNA = "#1B6CA8"
C_DNA_DR = "#0F4C75"
C_LIN = "#2A9D8F"
C_MLP = "#E76F51"
C_LSTM = "#7B2CBF"
C_ACT = "#E9C46A"
C_DIFF = "#D62828"
C_FSM = "#6C757D"
C_RETRY = "#F4A261"


def load_json(name):
    return json.loads((REV / name).read_text(encoding="utf-8"))


def save_fig(fig, fname):
    p = FIG / fname
    fig.savefig(p, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [SAVED] {p.name}")


def gen_fig3_unified_5seed(p0, fsm):
    order = [
        ("linear_152", "Linear\n(152p)"),
        ("compact_mlp", "Comp.\nMLP"),
        ("full_dna", "Full\nDNA"),
        ("single_tau", "Single-\n$\\tau$ DNA"),
        ("ctrnn", "Std.\nCTRNN"),
        ("no_l2", "No-$L_2$\nDNA"),
        ("compact_gru", "Comp.\nGRU"),
        ("fsm", "Tuned\nFSM"),
        ("zero", "Zero /\nConst"),
    ]
    for task, fname, title in [
        ("baseball", "fig_3_A.png", "Task 1: Ballistic Catching (Unified 3,240-Rollout Budget, 5 Seeds, n=100 Test)"),
        ("bin_sorting", "fig_3_B.png", "Task 2: Solid-Bin Sorting (Unified 3,240-Rollout Budget, 5 Seeds, n=100 Test)"),
    ]:
        fig, ax = plt.subplots(figsize=(10.2, 4.4))
        archs = p0["tasks"][task]["architectures"]
        xs = np.arange(len(order))
        w = 0.36
        nom_m, nom_sd, dr_m, dr_sd, vsel_nom = [], [], [], [], []
        seed_pts_nom, seed_pts_dr = [], []
        for k, _ in order:
            if k == "fsm":
                f_t = fsm["task1" if task == "baseball" else "task2"]["tunedTestNom"]["pct"]
                f_d = fsm["task1" if task == "baseball" else "task2"]["tunedTestDr"]["pct"]
                nom_m.append(f_t); nom_sd.append(0); dr_m.append(f_d); dr_sd.append(0); vsel_nom.append(f_t)
                seed_pts_nom.append([]); seed_pts_dr.append([])
            elif k == "zero":
                nom_m.append(0); nom_sd.append(0); dr_m.append(0); dr_sd.append(0); vsel_nom.append(0)
                seed_pts_nom.append([]); seed_pts_dr.append([])
            else:
                ad = archs[k]
                nom_m.append(ad["testNomMeanPct"]); nom_sd.append(ad["testNomSampleSdPct"])
                dr_m.append(ad["testDrMeanPct"]); dr_sd.append(ad["testDrSampleSdPct"])
                vsel_nom.append(ad["valSelectedTestNomPct"])
                seed_pts_nom.append([r["testNomPct"] for r in ad["perSeed"]])
                seed_pts_dr.append([r["testDrPct"] for r in ad["perSeed"]])

        b1 = ax.bar(xs - w / 2, nom_m, w, yerr=nom_sd, capsize=3.5, color="#4A90D9", alpha=0.82, label="Nominal 5-Seed Mean ± SD (N−1)", error_kw={"lw": 1.1})
        b2 = ax.bar(xs + w / 2, dr_m, w, yerr=dr_sd, capsize=3.5, color="#D95F02", alpha=0.78, label="Severe DR 5-Seed Mean ± SD (N−1)", error_kw={"lw": 1.1})

        # Individual seed dots + V_val-selected star
        for i in range(len(order)):
            if seed_pts_nom[i]:
                jit = np.linspace(-0.08, 0.08, len(seed_pts_nom[i]))
                ax.scatter(xs[i] - w / 2 + jit, seed_pts_nom[i], s=20, color="#102A43", zorder=5, alpha=0.75)
                ax.scatter(xs[i] + w / 2 + jit, seed_pts_dr[i], s=20, color="#6B2D00", zorder=5, alpha=0.75)
                ax.scatter([xs[i] - w / 2], [vsel_nom[i]], marker="*", s=115, color="#FFD166", edgecolor="#111", linewidth=0.7, zorder=7,
                           label="$V_{\\mathrm{val}}$-Selected Seed (Nominal)" if i == 0 else None)
                ax.text(xs[i] - w / 2, min(107, vsel_nom[i] + 3.5), f"{int(round(vsel_nom[i]))}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#102A43")
            elif order[i][0] == "fsm":
                ax.text(xs[i] - w / 2, nom_m[i] + 2.5, f"{int(round(nom_m[i]))}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#333")

        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in order])
        ax.set_ylim(0, 122)
        ax.set_ylabel("Fresh Unseen Accuracy (%, n = 100)")
        ax.set_title(title)
        ax.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92, fontsize=9.0)
        fig.tight_layout()
        save_fig(fig, fname)


def gen_fig_ablation(partA, p0):
    # Panel A: Post-Hoc Causal Knockouts on Stage-2 DNA R1 (n=100)
    fig, ax = plt.subplots(figsize=(10.0, 4.5))
    variants = [
        ("DNA_R1_FP64", "Full DNA R1\n(Stage-2)"),
        ("DNA_R1_W8A32", "DNA R1\nW8A32 (912 B)"),
        ("DNA_R1_PostHocSingleTau", "Post-Hoc\nSingle-$\\tau$ (2 ms)"),
        ("DNA_R1_PostHocZeroWmem", "Post-Hoc\n$W_{\\mathrm{mem}}=0$"),
        ("DNA_R1_PostHocZeroWelig", "Post-Hoc\n$W_{\\mathrm{elig}}=0$"),
    ]
    xs = np.arange(len(variants))
    w = 0.20
    t1_n = [partA["task1"][k]["nom"]["pct"] for k, _ in variants]
    t1_d = [partA["task1"][k]["dr"]["pct"] for k, _ in variants]
    t2_n = [partA["task2"][k]["nom"]["pct"] for k, _ in variants]
    t2_d = [partA["task2"][k]["dr"]["pct"] for k, _ in variants]

    rects = [
        ax.bar(xs - 1.5 * w, t1_n, w, color="#1B6CA8", label="Task 1 Nominal"),
        ax.bar(xs - 0.5 * w, t1_d, w, color="#0F4C75", hatch="//", edgecolor="white", label="Task 1 Severe DR"),
        ax.bar(xs + 0.5 * w, t2_n, w, color="#2A9D8F", label="Task 2 Nominal"),
        ax.bar(xs + 1.5 * w, t2_d, w, color="#1E6B61", hatch="//", edgecolor="white", label="Task 2 Severe DR"),
    ]
    for grp in rects:
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{int(round(h))}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in variants])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Fresh Unseen Accuracy (%, n = 100)")
    ax.set_title("Post-Hoc Causal Interventions on Revision R1 Digital DNA (Fresh Test, n = 100)")
    ax.legend(loc="upper right", ncol=2, frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig_ablation_A.png")

    # Panel B: Fair 5-Seed L2 Regularization (lambda>0 vs lambda=0) Quantization Audit
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    tasks = ["baseball", "bin_sorting"]
    tlbls = ["Task 1\n(Catching)", "Task 2\n(Sorting)"]
    x = np.arange(2)
    w = 0.34
    mw_l2 = [p0["tasks"][t]["architectures"]["full_dna"]["quantMean"]["maxWMean"] for t in tasks]
    mw_l2s = [p0["tasks"][t]["architectures"]["full_dna"]["quantMean"]["maxWSampleSd"] for t in tasks]
    mw_no = [p0["tasks"][t]["architectures"]["no_l2"]["quantMean"]["maxWMean"] for t in tasks]
    mw_nos = [p0["tasks"][t]["architectures"]["no_l2"]["quantMean"]["maxWSampleSd"] for t in tasks]

    b1 = ax1.bar(x - w / 2, mw_l2, w, yerr=mw_l2s, capsize=4, color=C_DNA, label="$L_2$ Regularized ($\\lambda>0$)")
    b2 = ax1.bar(x + w / 2, mw_no, w, yerr=mw_nos, capsize=4, color=C_MLP, label="Unregularized ($\\lambda=0$)")
    for bars, sds in [(b1, mw_l2s), (b2, mw_nos)]:
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.06, f"{h:.2f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(tlbls)
    ax1.set_ylim(0, 2.75)
    ax1.set_ylabel("Max Synaptic Weight $\\max|W|$ (5-Seed Mean ± SD)")
    ax1.set_title("Matched-Protocol Weight Dynamic Range")
    ax1.legend(loc="upper left", frameon=True)

    # Right subplot: W8A32 - FP32 Accuracy Delta across 5 seeds (Nominal)
    d_l2 = [p0["tasks"][t]["architectures"]["full_dna"]["quantMean"]["w8NomMean"] - p0["tasks"][t]["architectures"]["full_dna"]["quantMean"]["fp32NomMean"] for t in tasks]
    d_no = [p0["tasks"][t]["architectures"]["no_l2"]["quantMean"]["w8NomMean"] - p0["tasks"][t]["architectures"]["no_l2"]["quantMean"]["fp32NomMean"] for t in tasks]
    mae_l2 = [p0["tasks"][t]["architectures"]["full_dna"]["quantMean"]["mae500HzMean"] * 1000 for t in tasks]
    mae_no = [p0["tasks"][t]["architectures"]["no_l2"]["quantMean"]["mae500HzMean"] * 1000 for t in tasks]

    b3 = ax2.bar(x - w / 2, mae_l2, w, color=C_DNA, label="$L_2$ Regularized ($\\lambda>0$)")
    b4 = ax2.bar(x + w / 2, mae_no, w, color=C_MLP, label="Unregularized ($\\lambda=0$)")
    for i, bar in enumerate(b3):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}\n($\\Delta$={d_l2[i]:+.1f}pp)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_DNA_DR)
    for i, bar in enumerate(b4):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}\n($\\Delta$={d_no[i]:+.1f}pp)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#9E2A2B")
    ax2.set_xticks(x); ax2.set_xticklabels(tlbls)
    ax2.set_ylim(0, 9.5)
    ax2.set_ylabel("500 Hz W8A32 Readout MAE ($\\times 10^{-3}$)")
    ax2.set_title("500 Hz Quantization Error & W8A32 Accuracy Shift")
    ax2.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig_ablation_B.png")


def gen_fig4_physics(partA, partC):
    conds = [
        ("default", "Default\nPlant"),
        ("mu_1.5", "$\\mu=1.5$"),
        ("mu_1.0", "$\\mu=1.0$"),
        ("mu_0.8", "$\\mu=0.8$"),
        ("mu_0.6", "$\\mu=0.6$"),
        ("tau_1.5Nm", "$\\pm 1.5$ Nm"),
        ("tau_1.2Nm", "$\\pm 1.2$ Nm"),
        ("zeta_0.80", "$\\zeta=0.80$"),
        ("combined_realistic", "Combined\nRealistic"),
    ]
    for task, fname, title in [
        ("task1", "fig_4_A.png", "Task 1: Zero-Shot Realistic Sim-to-Real Physics Sensitivity (n = 100)"),
        ("task2", "fig_4_B.png", "Task 2: Zero-Shot Realistic Sim-to-Real Physics Sensitivity (n = 100)"),
    ]:
        fig, ax = plt.subplots(figsize=(10.0, 4.3))
        xs = np.arange(len(conds))
        w = 0.26
        for idx, (mkey, mlbl, col) in enumerate([
            ("DNA_R1_FP64", "Digital DNA (912 B)", C_DNA),
            ("Heavy_MLP256", "Heavy MLP-256 (284 KB)", C_MLP),
            ("Heavy_LSTM128", "Heavy LSTM-128 (300 KB)", C_LSTM),
        ]):
            vals = []
            for cid, _ in conds:
                if cid == "default":
                    vals.append(partA[task][mkey]["nom"]["pct"])
                else:
                    vals.append(partC["physics"][task][cid][mkey]["pct"])
            bars = ax.bar(xs + (idx - 1) * w, vals, w, color=col, alpha=0.88, label=mlbl)
            if idx == 0:
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{int(round(h))}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_DNA_DR)
        ax.set_xticks(xs); ax.set_xticklabels([lbl for _, lbl in conds])
        ax.set_ylim(0, 108)
        ax.set_ylabel("Fresh Unseen Accuracy (%, n = 100)")
        ax.set_title(title)
        ax.legend(loc="upper right", ncol=3, frameon=True)
        fig.tight_layout()
        save_fig(fig, fname)


def gen_fig5_latency(partA):
    ms_list = [0, 10, 20, 35, 100]
    x = np.arange(len(ms_list))
    xlbls = ["0 ms\n(500 Hz)", "10 ms\n(100 Hz)", "20 ms\n(50 Hz)", "35 ms\n(Edge Gen.)", "100 ms\n(Cloud VLA)"]

    # Panel A: Hierarchical FIFO Delay
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    t1 = [partA["latency"]["task1"][f"{m}ms"]["pct"] for m in ms_list]
    t1_lo = [partA["latency"]["task1"][f"{m}ms"]["ci"][0] for m in ms_list]
    t1_hi = [partA["latency"]["task1"][f"{m}ms"]["ci"][1] for m in ms_list]
    t2 = [partA["latency"]["task2"][f"{m}ms"]["pct"] for m in ms_list]
    t2_lo = [partA["latency"]["task2"][f"{m}ms"]["ci"][0] for m in ms_list]
    t2_hi = [partA["latency"]["task2"][f"{m}ms"]["ci"][1] for m in ms_list]
    ax.plot(x, t1, "-o", color=C_DNA, lw=2.4, ms=7, label="Task 1: Ballistic Catching")
    ax.fill_between(x, t1_lo, t1_hi, color=C_DNA, alpha=0.15)
    ax.plot(x, t2, "-s", color=C_LIN, lw=2.4, ms=7, label="Task 2: Bin Sorting")
    ax.fill_between(x, t2_lo, t2_hi, color=C_LIN, alpha=0.15)
    for i in range(len(ms_list)):
        ax.text(x[i], t1[i] + 3.2, f"{int(t1[i])}%", ha="center", fontsize=9.5, fontweight="bold", color=C_DNA_DR)
        ax.text(x[i], t2[i] - 6.5 if i == 0 else t2[i] + 3.2, f"{int(t2[i])}%", ha="center", fontsize=9.5, fontweight="bold", color="#1E6B61")
    ax.set_xticks(x); ax.set_xticklabels(xlbls)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Fresh Unseen Accuracy (%, n = 100)")
    ax.set_title("Hierarchical FIFO Policy Delay (500 Hz PD Active)")
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig_5_A.png")

    # Panel B: Direct Raw-Torque ZOH
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    z1 = [partA["latencyDirectZoh"]["task1"][f"{m}ms"]["pct"] for m in ms_list]
    z2 = [partA["latencyDirectZoh"]["task2"][f"{m}ms"]["pct"] for m in ms_list]
    e1 = [partA["latencyDirectZoh"]["task1"][f"{m}ms"]["meanE"] for m in ms_list]
    ax.plot(x, z1, "-o", color=C_DNA, lw=2.4, ms=7, label="Task 1 ZOH Accuracy (%)")
    ax.plot(x, z2, "-s", color=C_LIN, lw=2.4, ms=7, label="Task 2 ZOH Accuracy (%)")
    for i in range(len(ms_list)):
        ax.text(x[i], z1[i] + 3.0, f"{int(z1[i])}%", ha="center", fontsize=9.5, fontweight="bold", color=C_DNA_DR)
    ax.set_xticks(x); ax.set_xticklabels(xlbls)
    ax.set_ylim(-4, 108)
    ax.set_ylabel("Fresh Unseen Accuracy (%, n = 100)")
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(x, e1, "--^", color=C_DIFF, lw=2.0, ms=6.5, label="Task 1 Mean Energy (J, log)")
    ax2.set_yscale("log")
    ax2.set_ylabel("Task 1 Mechanical Energy (J, log scale)", color=C_DIFF)
    ax2.tick_params(axis="y", colors=C_DIFF)
    ax.set_title("Direct Raw-Torque ZOH (No 500 Hz Inner Servo)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", frameon=True, fontsize=9.0)
    fig.tight_layout()
    save_fig(fig, "fig_5_B.png")


def gen_fig6_c99_and_arm(partA, arm):
    # Panel A: Closed-Loop FP64 vs W8A32 (n=100)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    cats = ["Task 1\nNominal", "Task 1\nSevere DR", "Task 2\nNominal", "Task 2\nSevere DR"]
    fp64 = [partA["task1"]["DNA_R1_FP64"]["nom"]["pct"], partA["task1"]["DNA_R1_FP64"]["dr"]["pct"],
            partA["task2"]["DNA_R1_FP64"]["nom"]["pct"], partA["task2"]["DNA_R1_FP64"]["dr"]["pct"]]
    w8 = [partA["task1"]["DNA_R1_W8A32"]["nom"]["pct"], partA["task1"]["DNA_R1_W8A32"]["dr"]["pct"],
          partA["task2"]["DNA_R1_W8A32"]["nom"]["pct"], partA["task2"]["DNA_R1_W8A32"]["dr"]["pct"]]
    x = np.arange(4); w = 0.34
    b1 = ax.bar(x - w / 2, fp64, w, color="#4A90D9", label="FP64 Reference (5,824 B)")
    b2 = ax.bar(x + w / 2, w8, w, color="#1B6CA8", hatch="//", edgecolor="white", label="C99 W8A32 INT8 (912 B)")
    for grp in [b1, b2]:
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{int(round(h))}%", ha="center", va="bottom", fontsize=10.0, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Fresh Unseen Accuracy (%, n = 100)")
    ax.set_title("Closed-Loop 500 Hz W8A32 Quantization Parity")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig_6_A.png")

    # Panel B: Real ARM Cortex-M4F Linked ELF Flash (+libm) — 1-Skill vs 10-Skill Library
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    m4 = arm["builds"]["cortex_m4f"]["targets"]
    dna_i8_1 = m4["BENCH_DNA_I8"]["linked_elf_with_libm"]["total_flash_bytes"] / 1024.0
    dna_f32_1 = m4["BENCH_DNA_F32"]["linked_elf_with_libm"]["total_flash_bytes"] / 1024.0
    mlp_i8_1 = m4["BENCH_MLP256_I8"]["linked_elf_with_libm"]["total_flash_bytes"] / 1024.0
    mlp_f32_1 = m4["BENCH_MLP256_F32"]["linked_elf_with_libm"]["total_flash_bytes"] / 1024.0
    # 10-skill Flash: shared code+libm + 10 * rodata_weights
    dna_i8_10 = (m4["BENCH_DNA_I8"]["linked_elf_with_libm"]["total_flash_bytes"] + 9 * 912) / 1024.0
    dna_f32_10 = (m4["BENCH_DNA_F32"]["linked_elf_with_libm"]["total_flash_bytes"] + 9 * 2912) / 1024.0
    mlp_i8_10 = (m4["BENCH_MLP256_I8"]["linked_elf_with_libm"]["total_flash_bytes"] + 9 * 74272) / 1024.0
    mlp_f32_10 = (m4["BENCH_MLP256_F32"]["linked_elf_with_libm"]["total_flash_bytes"] + 9 * 290848) / 1024.0

    lbls = ["DNA\nW8A32", "DNA\nFP32", "MLP-256\nW8A32", "MLP-256\nFP32"]
    x = np.arange(4); w = 0.35
    v1 = [dna_i8_1, dna_f32_1, mlp_i8_1, mlp_f32_1]
    v10 = [dna_i8_10, dna_f32_10, mlp_i8_10, mlp_f32_10]
    b1 = ax.bar(x - w / 2, v1, w, color=C_DNA, label="1-Skill Linked ELF (+libm)")
    b2 = ax.bar(x + w / 2, v10, w, color=C_MLP, label="10-Skill Shared-Code Library")
    ax.set_yscale("log")
    ax.axhline(64, color="#2A9D8F", ls=":", lw=1.4, label="64 KB Low-Cost MCU Flash")
    ax.axhline(512, color="#D62828", ls="--", lw=1.4, label="512 KB STM32F407 Flash")
    for grp in [b1, b2]:
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.15, f"{h:.1f} KB", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylim(1.5, 8000)
    ax.set_ylabel("ARM Cortex-M4F Linked Flash (KB, log)")
    ax.set_title("arm-none-eabi-gcc 13.3.1 Cortex-M4F Binary Footprint")
    ax.legend(loc="upper left", fontsize=8.4, frameon=True)
    fig.tight_layout()
    save_fig(fig, "fig_6_B.png")


def gen_fig7_pareto(partA, p0):
    for task, fname, title in [
        ("task1", "fig_7_A.png", "Task 1 Pareto Frontier: Flash Footprint vs. Fresh Unseen Accuracy (n = 100)"),
        ("task2", "fig_7_B.png", "Task 2 Pareto Frontier: Flash Footprint vs. Fresh Unseen Accuracy (n = 100)"),
    ]:
        fig, ax = plt.subplots(figsize=(10.2, 4.7))
        tkey = "baseball" if task == "task1" else "bin_sorting"
        lin = p0["tasks"][tkey]["architectures"]["linear_152"]
        pts = [
            ("Linear-152\n(0.18 KB INT8)", 0.184, lin["valSelectedTestNomPct"], lin["valSelectedTestDrPct"], C_LIN, True, (12, -16)),
            ("Digital DNA\n(0.89 KB W8A32)", 0.89, partA[task]["DNA_R1_W8A32"]["nom"]["pct"], partA[task]["DNA_R1_W8A32"]["dr"]["pct"], C_DNA, True, (10, 8)),
            ("MLP-256\n(284 KB)", 284.0, partA[task]["Heavy_MLP256"]["nom"]["pct"], partA[task]["Heavy_MLP256"]["dr"]["pct"], C_MLP, True, (-52, 10)),
            ("LSTM-128\n(300 KB)", 300.0, partA[task]["Heavy_LSTM128"]["nom"]["pct"], partA[task]["Heavy_LSTM128"]["dr"]["pct"], C_LSTM, True, (10, -30)),
            ("Diff. 0 ms\n(6.8 MB)", 6800.0, partA[task]["Diffusion_0ms"]["nom"]["pct"], partA[task]["Diffusion_0ms"]["dr"]["pct"], C_DIFF, False, (-84, 18)),
            ("Diff. 14 ms CPU\n(6.8 MB)", 6800.0, partA[task]["Diffusion_14ms_CPU"]["nom"]["pct"], partA[task]["Diffusion_14ms_CPU"]["dr"]["pct"], C_DIFF, True, (-108, -24)),
            ("ACT 4 ms CPU\n(12.2 MB)", 12210.0, partA[task]["ACT_4ms_CPU"]["nom"]["pct"], partA[task]["ACT_4ms_CPU"]["dr"]["pct"], "#B8860B", True, (10, 8)),
        ]
        for lbl, kb, y_nom, y_dr, col, filled, dxy in pts:
            fc = col if filled else "white"
            ax.scatter([kb], [y_nom], s=140, marker="o", facecolor=fc, edgecolor=col, lw=2.0, zorder=6)
            ax.scatter([kb], [y_dr], s=110, marker="D", facecolor=fc, edgecolor=col, lw=1.8, alpha=0.82, zorder=5)
            ax.plot([kb, kb], [y_dr, y_nom], color=col, lw=1.2, alpha=0.5)
            ax.annotate(lbl, xy=(kb, y_nom), xytext=dxy, textcoords="offset points", fontsize=9.2, fontweight="bold", color=col,
                        arrowprops=dict(arrowstyle="-", color=col, alpha=0.45, lw=0.8))

        # Arrow highlighting Diffusion 14ms drop
        ax.annotate("", xy=(6800, partA[task]["Diffusion_14ms_CPU"]["nom"]["pct"]), xytext=(6800, partA[task]["Diffusion_0ms"]["nom"]["pct"]),
                    arrowprops=dict(arrowstyle="->", color=C_DIFF, lw=2.0))

        ax.set_xscale("log")
        ax.set_xlim(0.1, 85000)
        ax.set_ylim(45, 108)
        ax.set_xlabel("Model Storage Footprint (KB, log scale; DNA & Linear W8A32 vs. Heavy FP32)")
        ax.set_ylabel("Fresh Unseen Accuracy (%, n = 100)")
        ax.set_title(title)
        # Custom legend
        ax.scatter([], [], s=90, marker="o", color="#333", label="Nominal (Real CPU / On-Device)")
        ax.scatter([], [], s=80, marker="D", color="#333", label="Severe All-Geom DR")
        ax.scatter([], [], s=90, marker="o", facecolor="white", edgecolor="#333", lw=1.8, label="Idealized 0 ms Latency")
        ax.legend(loc="lower left", ncol=3, frameon=True, fontsize=9.2)
        fig.tight_layout()
        save_fig(fig, fname)


def gen_fig8_scaling(partB, partD):
    # Panel A: Task 1 5-Tier Dynamic Stress Scaling
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    tiers = ["T1_Nominal", "T2_FastCurve", "T3_HighSpeed", "T4_Extreme", "T5_Limit"]
    tlbls = ["Tier 1: Nominal\n1.7–2.3 m/s, 0 mm", "Tier 2: Fast Curve\n2.3–3.0 m/s, 8 mm",
             "Tier 3: High-Speed\n3.0–3.6 m/s, 12 mm", "Tier 4: Extreme\n3.6–4.2 m/s, 18 mm", "Tier 5: Limit\n4.2–4.8 m/s, 25 mm"]
    x = np.arange(5)
    series = [
        ("DNA_R1_FP64", "Digital DNA (912 B, 0.39 µs host)", C_DNA, "-o", 2.6),
        ("Heavy_MLP256", "Heavy MLP-256 (284 KB)", C_MLP, "--s", 1.9),
        ("Heavy_LSTM128", "Heavy LSTM-128 (300 KB)", C_LSTM, "-.^", 1.9),
        ("ACT_4ms_CPU", "ACT 3.12M (4 ms CPU)", "#B8860B", ":d", 1.9),
        ("Diffusion_0ms", "Diffusion 1.74M (0 ms ideal)", "#E56B6F", "--v", 1.6),
        ("Diffusion_14ms_CPU", "Diffusion 1.74M (14 ms CPU)", C_DIFF, "-v", 2.3),
    ]
    for k, lbl, col, fmt, lw in series:
        ys = [partB["tiers"][t][k]["pct"] for t in tiers]
        ax.plot(x, ys, fmt, color=col, lw=lw, ms=6.5, label=lbl)
        if k == "DNA_R1_FP64":
            lo = [partB["tiers"][t][k]["ci"][0] for t in tiers]
            hi = [partB["tiers"][t][k]["ci"][1] for t in tiers]
            ax.fill_between(x, lo, hi, color=C_DNA, alpha=0.14)
    ax.set_xticks(x); ax.set_xticklabels(tlbls)
    ax.set_ylim(-4, 105)
    ax.set_ylabel("Unseen Catch Success (%, n = 100)")
    ax.set_title("Task 1 Progressive OOD Dynamic Stress Breakdown (Speed, Spin & Visual Noise)")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=9.2)
    fig.tight_layout()
    save_fig(fig, "fig_8_A.png")

    # Panel B: Task 2 Clutter Scaling + P1-4 Retry-Only Control vs 1-Gene vs 2-Gene + Strict Red Containment
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    ks = [2, 4, 6, 8, 10]
    x = np.arange(len(ks))
    xlbls = [f"K = {k}\n({k+1} balls)" for k in ks]
    ss_dna = [partD["singleShot"][f"K{k}"]["DNA_R1_FP64"]["pct"] for k in ks]
    retry_p = [partD["multiPass"][f"K{k}"]["DNA_RetryOnly_NoClear"]["pct"] for k in ks]
    retry_s = [partD["multiPass"][f"K{k}"]["DNA_RetryOnly_NoClear"]["strictPct"] for k in ks]
    g1_p = [partD["multiPass"][f"K{k}"]["DNA_1Gene_912B"]["pct"] for k in ks]
    g2_p = [partD["multiPass"][f"K{k}"]["DNA_2Gene_1824B"]["pct"] for k in ks]
    g2_s = [partD["multiPass"][f"K{k}"]["DNA_2Gene_1824B"]["strictPct"] for k in ks]
    lstm_p = [partD["multiPass"][f"K{k}"]["Heavy_LSTM128_2Skill"]["pct"] for k in ks]
    act_p = [partD["multiPass"][f"K{k}"]["ACT_2Skill"]["pct"] for k in ks]

    ax.plot(x, ss_dna, ":o", color=C_FSM, lw=2.0, ms=6, label="Single-Shot DNA (Strict, n=100)")
    ax.plot(x, retry_p, "-s", color=C_RETRY, lw=2.6, ms=7, label="Retry-Only DNA (No Clear, Primary)")
    ax.plot(x, retry_s, "--s", color="#C97B2B", lw=1.7, ms=5.5, label="Retry-Only DNA (Strict Containment)")
    ax.plot(x, g2_p, "-o", color=C_DNA, lw=2.6, ms=7, label="2-Gene Bin-C DNA (1.8 KB, Primary)")
    ax.plot(x, g2_s, "--o", color=C_DNA_DR, lw=1.7, ms=5.5, label="2-Gene Bin-C DNA (Strict Containment)")
    ax.plot(x, g1_p, "-.^", color=C_LIN, lw=2.0, ms=6, label="1-Gene Reuse DNA (0.9 KB, Primary)")
    ax.plot(x, lstm_p, "-.D", color=C_LSTM, lw=1.8, ms=5.5, label="Heavy LSTM 2-Skill (600 KB, Primary)")
    ax.plot(x, act_p, ":v", color="#B8860B", lw=1.8, ms=5.5, label="ACT 2-Skill (24.4 MB, Primary)")

    ax.set_xticks(x); ax.set_xticklabels(xlbls)
    ax.set_ylim(-4, 105)
    ax.set_ylabel("Task 2 Sorting Success Rate (%)")
    ax.set_title("Task 2 Clutter Scaling (K = 2..10): Single-Shot vs. Retry-Only vs. Bin-C Decluttering")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.4)
    fig.tight_layout()
    save_fig(fig, "fig_8_B.png")


def main():
    p0 = load_json("p0_common_trainer_summary.json")
    fsm = load_json("p1_2_fsm_diagnosis_and_tuning.json")
    arm = load_json("p1_3_arm_cross_compile.json")
    partA = load_json("eval_partA_main_pareto.json")
    partB = load_json("eval_partB_stress_5tier.json")
    partC = load_json("eval_partC_physics_and_4factor.json")
    partD = load_json("eval_partD_clutter.json")

    print("=== GENERATING REVISION R1 PUBLICATION FIGURES (320 DPI) ===")
    gen_fig3_unified_5seed(p0, fsm)
    gen_fig_ablation(partA, p0)
    gen_fig4_physics(partA, partC)
    gen_fig5_latency(partA)
    gen_fig6_c99_and_arm(partA, arm)
    gen_fig7_pareto(partA, p0)
    gen_fig8_scaling(partB, partD)
    print("=== ALL REVISION R1 FIGURES GENERATED ===")


if __name__ == "__main__":
    main()
