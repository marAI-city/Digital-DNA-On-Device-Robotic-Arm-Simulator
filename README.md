# Digital DNA: Sub-Kilobyte Dual-Timescale Neural Controllers for Real-Time Dexterous Robotic Manipulation

[![Live Demo (GitHub Pages)](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0284c7?logo=github)](https://marai-city.github.io/Digital-DNA-On-Device-Robotic-Arm-Simulator/)
[![Physics](https://img.shields.io/badge/Physics-MuJoCo%20WASM%20500Hz-10b981)](https://mujoco.org/)
[![Edge MCU](https://img.shields.io/badge/Edge%20C99-912B%20W8A32%20%7C%204.0KB%20ARM%20ELF-8b5cf6)](./presets/training_checkpoints/benchmark_suite/digital_dna_mcu_r1.h)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

> **📘 Detailed Step-by-Step Execution Guide:** [HOW_TO_RUN.md](./HOW_TO_RUN.md)  
> **🛠️ STM32 ARM Cortex-M4F/M7 Cross-Compilation & DWT Timing Guide:** [edge_c/BUILD_STM32.md](./edge_c/BUILD_STM32.md)

An open-source **500 Hz 21-DoF MuJoCo WASM + Three.js 3D simulation testbed** and **zero-dependency ISO C99 edge microcontroller firmware suite** for real-time dexterous manipulation on a 6-DoF UR5e-class arm paired with a 15-DoF anthropomorphic five-finger hand.

---

## Verified Quantitative Results (Validation-Only Selection, Held-Out $n = 100$ Test Sets)

All benchmark checkpoints and raw JSON evaluation logs are archived in [`presets/training_checkpoints/benchmark_suite/`](./presets/training_checkpoints/benchmark_suite/). Runtime seed-partition checks (`assertDisjointSeedPartitions`) enforce 0% overlap across training (`16001..29999`), validation (`41001..43020`), demonstration collection (`31001..33500`), and held-out test suites (`50001..65100`).

### 1. Accuracy–Memory–Latency Pareto Frontier ($n = 100$ Held-Out Seeds per Task)
Heavy baselines are trained via multi-regime noisy behavioral cloning from Digital DNA demonstrations on strictly disjoint seeds (matched-interface capacity references, not independent from-scratch deep RL upper bounds):

| Control Policy Model | Params | Flash (FP32 / INT8) | Amortized 500 Hz FLOPs/step | CPU-1T Latency | Task 1 Nom / DR | Task 2 Nom / DR |
|---|---:|---:|---:|---:|---:|---:|
| Static Linear-152 (SPG-NES) | 152 | 0.61 KB / 0.18 KB | 0.30 K | <0.001 ms | 99% / 87% | 68% / 67% |
| **Digital DNA (SPG-NES, W8A32)** | **728** | **2.84 KB / 0.89 KB** | **1.54 K** | **0.0004 ms (host i5)** | **90% / 84%** | **79% / 63%** *(FP64: 74%/62%)* |
| Classical Analytical FSM ($V_{\text{val}}$-tuned) | 0 | 0 KB | 0.85 K | <0.001 ms | 0% / 0% | 36% / 7% |
| Heavy MLP-256 (Noisy BC) | 72.7 K | 284.0 KB / 74.6 KB | 144.4 K | 0.037 ms | 90% / 85% | 79% / 62% |
| Heavy LSTM-128 (Seq-BC) | 76.8 K | 300.0 KB / 78.8 KB | 151.6 K | 0.102 ms | 89% / 84% | 82% / 62% |
| ACT Transformer (0 ms ideal / 4 ms CPU) | 3.12 M | 12.21 MB / 3.20 MB | 4.80 M | 2.10 ms (4 ms) | 89→87% / 81→78% | 82→76% / 61→60% |
| 1D-UNet Diffusion (0 ms ideal) | 1.74 M | 6.80 MB / 1.79 MB | 10.31 M | (0 ms) | 88% / 84% | 79% / 62% |
| **1D-UNet Diffusion (14 ms real CPU)** | **1.74 M** | **6.80 MB / 1.79 MB** | **10.31 M** | **13.36 ms (14 ms)** | **63% / 61%** *(−25 pp)* | **73% / 54%** |

* **Non-Inferiority ($\Delta = 5.0\%\text{p}$, Holm–Bonferroni):** Established across all 4 primary 0 ms heavy baselines on Task 1 Nominal ($p_{\text{NI}} \le 0.0006$) and 3/4 on Task 1 DR; on Task 2 Nominal heavy baselines hold a 5–8 pp edge over FP64 DNA (`79–82% vs 74%`, while W8A32 DNA attains `79%`), and Task 2 Severe DR shows no statistically significant difference (`61–62%`, McNemar $p=1.00$).
* **Unified 5-Seed Ablations & Scaffold Controls:** Zero/Constant outputs score **0%/0%** on both tasks; Static Linear-152 reaches **99%/87%** (T1, 5-seed mean `55.0±50.8%`) and **68%/67%** (T2, `32.0±32.7%`). Under identical 3,240-rollout budgets, Single-$\tau$ DNA (`35.4±34.3%` T2) and Standard CTRNN (`31.2%` T1 / `35.2%` T2) also converge reliably.
* **Realistic Sim-to-Real Physics Boundary:** Under combined realistic $\mu_{\text{eff}}=0.8$, $\pm 1.5\text{ N}\cdot\text{m}$ finger torque cap, and $\zeta=0.80$ contact damping, zero-shot accuracy drops to **49% T1 / 40% T2** for DNA (**48%/49%** MLP-256, **47%/61%** LSTM-128).

### 2. Dense Clutter ($K \in \{2,4,6,8,10\}$) — Retry-Only Control vs. Bin-C Staging
Single-shot extraction collapses uniformly across all models (`67–73%` at $K=2$ down to `3–5%` at $K=10$). Adding an explicit **Retry-Only Control** (up to 4 direct picks, zero clearing) shows that multi-pass retrying drives most primary recovery (`K=6: 56%`, `K=8: 34%`, `K=10: 22%`) while preserving higher **strict zero-spillage Red containment** (`42% vs. 16%` at $K=6$, $p=0.0010$; `18% vs. 4%` at $K=8$, $p=0.0391$) than repeated Bin-C clearing passes (`2-Gene DNA`: `46%/16%` at $K=6$, `36%/4%` at $K=8$; `LSTM 2-Skill`: `44%/18%`, `34%/12%`).

### 3. Host-Side ISO C99 & Official ARM Cortex-M4F / Cortex-M7 Cross-Compilation
- **Host-Side C99 Verification (Desktop Intel Core i5-14500, `gcc -std=c99 -O2 -Wall -Wextra -Werror`):** All 3 motor genes (`Catch`, `Sort-B`, `Clear-C`) execute in **0.321–0.323 µs** (FP32) and **0.391–0.398 µs** (W8A32) with `1.0e-7` FP32 MAE and `0.0040–0.0055` W8A32 MAE.
- **ARM Cortex-M4F & Cortex-M7 Linked ELF (`arm-none-eabi-gcc 13.3.1`, incl. `libm` `tanhf`):**
  - **DNA W8A32:** **4,012 B Flash** (3.9 KB) / **1,104 B SRAM** (10-skill shared-code library: **11.9 KB**)
  - **MLP-256 W8A32:** **77,116 B Flash** (75.3 KB) / **3,152 B SRAM** (10-skill library: **728.1 KB**, exceeding 512 KB STM32F407 Flash)
  - *Physical STM32 DWT cycle timing is pending physical MCU hardware access (ready-to-flash DWT benchmark in [`edge_c/stm32_dwt_benchmark.c`](./edge_c/stm32_dwt_benchmark.c)).*

---

## Quick Start & Benchmark Reproduction

### 1. Run Interactive 3D Web Simulator
```bash
git clone https://github.com/marAI-city/Digital-DNA-On-Device-Robotic-Arm-Simulator.git
cd Digital-DNA-On-Device-Robotic-Arm-Simulator/web
npm install
npm run dev
```
Open **`http://localhost:5173/`** in Chrome/Edge. Full setup instructions are in [HOW_TO_RUN.md](./HOW_TO_RUN.md).

### 2. Reproduce Full Benchmark & Firmware Audits
```bash
cd web
node scripts/run_bench_unified_pool.mjs              # 72-run unified 5-seed architectural & ablation benchmark
npx tsx scripts/bench_fsm_tuning.ts                  # FSM failure diagnosis & V_val-only threshold tuning
npx tsx scripts/bench_stage2_refine.ts baseball      # Stage-2 V_val-only DR refinement (Task 1 & Task 2)
npx tsx scripts/bench_stage2_refine.ts bin_sorting
npx tsx scripts/bench_export_c99.ts                  # Export 3-gene ISO C99 header + 500 Hz traces
python scripts/bench_verify_c99.py                   # Host-side ISO C99 verification (GCC)
bash scripts/bench_arm_compile.sh                    # ARM Cortex-M4F/M7 cross-compilation (arm-none-eabi-gcc)
npx tsx scripts/bench_full_eval.ts --part=all        # Held-out n=100 Pareto, 5-tier, Physics, Clutter & Retry-Only
python scripts/bench_run_stats.py                    # Sample SD (N-1), Wilson CI, 5pp Non-Inferiority, Holm-Bonferroni
```

---

## Repository Structure & License
- `web/` — 500 Hz MuJoCo WASM + Three.js 3D simulator, baseline policies, Vitest physics tests, and benchmark scripts.
- `edge_c/` — Zero-dependency ISO C99 firmware headers, STM32 DWT benchmark (`stm32_dwt_benchmark.c`), and `BUILD_STM32.md`.
- `presets/training_checkpoints/benchmark_suite/` — Validation-selected Digital DNA genomes, raw JSON benchmark logs, C99 header, and statistical audit outputs.
- Released under the **[MIT License](./LICENSE)**.
