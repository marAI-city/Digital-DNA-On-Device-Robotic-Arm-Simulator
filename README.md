# Digital DNA: Sub-Kilobyte Dual-Timescale Neural Controllers for Real-Time Dexterous Robotic Manipulation

[![Live Demo (GitHub Pages)](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0284c7?logo=github)](https://marai-city.github.io/Digital-DNA-On-Device-Robotic-Arm-Simulator/)
[![Physics](https://img.shields.io/badge/Physics-MuJoCo%20WASM%20500Hz-10b981)](https://mujoco.org/)
[![Edge MCU](https://img.shields.io/badge/Edge%20C99-912B%20W8A32%20%7C%2096B%20SRAM-8b5cf6)](./edge_c/digital_dna_mcu.h)
[![Target Journal](https://img.shields.io/badge/Target%20Journal-JCDE%20(Oxford)-f97316)](https://academic.oup.com/jcde/pages/general-instructions)

> **📘 Detailed Step-by-Step Reviewer & User Execution Guide:** [HOW_TO_RUN.md](./HOW_TO_RUN.md)

An open-source **500 Hz 21-DoF MuJoCo WASM + Three.js 3D research testbed** and **zero-dependency ISO C99 edge microcontroller firmware suite** accompanying the *Journal of Computational Design and Engineering (JCDE)* manuscript:

> **Digital DNA: Sub-Kilobyte Dual-Timescale Neural Controllers for Real-Time Dexterous Robotic Manipulation**  
> Sooyoung Jang, Sungpil Woo, and Ahyun Lee (Hanbat National University)

---

## Key Highlights & Verified Quantitative Results

The robot is a physically unconstrained **21-DoF UR5e Arm (6 DoF) + Anatomical 5-Finger Human Hand (15 DoF = 71.4% hand actuators)** at **500 Hz RK4** with zero paddle discs and zero weld/magnet cheats. **Digital DNA** embeds a **728-active-parameter dual-timescale continuous-time neural core** (**912 B W8A32 Flash per skill gene**, **2,736 B total across 3 genes**, **96 B persistent state SRAM**, **1,536 core FLOPs/step**, **0.58–0.70 µs/step** host C99) atop a shared 21-DoF operational-space impedance and five-finger postural synergy interface.

### 1. Accuracy–Memory–Latency Pareto Frontier ($n = 100$ Unseen Seeds per Task)
Benchmarked against converged heavy baselines trained via closed-loop DAgger (Task 1 & Bin-C clearing) and behavioral cloning (Task 2 base sorting):

| Control Policy Model | Params | Flash (FP32 / INT8) | Amortized 500 Hz FLOPs/step | CPU-1T Latency | Task 1 Nom / DR | Task 2 Nom / DR |
|---|---:|---:|---:|---:|---:|---:|
| **Digital DNA (SPG-NES, W8A32)** | **728** | **2.84 KB / 0.89 KB** | **1.54 K** | **0.0006 ms** | **96% / 90%** | **78% / 87%** |
| Classical Analytical FSM | 0 | 0 KB | 0.85 K | <0.001 ms | 0% / 0% | 20% / 12% |
| Heavy MLP-256 (DAgger / BC) | 72.7 K | 284.0 KB / 74.6 KB | 144.4 K | 0.037 ms | 94% / 94% | 74% / 83% |
| Heavy LSTM-128 (DAgger / Seq-BC) | 76.8 K | 300.0 KB / 78.8 KB | 151.6 K | 0.102 ms | 95% / 94% | 78% / 83% |
| ACT Transformer (0 ms ideal / 4 ms CPU) | 3.12 M | 12.21 MB / 3.20 MB | 4.80 M | 2.10 ms (4 ms) | 93% / 94% | 79→77% / 88→85% |
| 1D-UNet Diffusion (0 ms ideal) | 1.74 M | 6.80 MB / 1.79 MB | 10.31 M | (0 ms) | 95% / 95% | 80% / 85% |
| **1D-UNet Diffusion (14 ms real CPU)** | **1.74 M** | **6.80 MB / 1.79 MB** | **10.31 M** | **13.36 ms (14 ms)** | **88% / 87%** *(p=0.0215)* | **79% / 79%** |

* **Pareto Efficiency:** Digital DNA retains **95–100%** of converged heavy-model closed-loop dexterity at **$84\times$–$3{,}680\times$ smaller same-precision INT8 storage** ($319\times$–$13{,}700\times$ vs. FP32) and **$94\times$–$6{,}714\times$ fewer amortized 500 Hz FLOPs** ($94\times$–$107{,}400\times$ per query), while avoiding the real 14 ms CPU latency lag that degrades iterative diffusion policies on high-speed dynamic catching.

### 2. High-Density Clutter Scaling ($K \in \{2,4,6,8,10\}$) & Modular Bin-C Decluttering
When single-shot extraction collapses universally across all model scales (`1–14%` at $K \ge 6$), a 1–10 Hz visual-verification coordinator driving a modular **912 B (1-Gene) / 1,824 B (2-Gene)** Digital DNA skill bank over solid Auxiliary Staging **Bin C** restores sorting accuracy into the same band as **284 KB–24.4 MB** heavy skill banks (`K=4: 80–86%`, `K=6: 38–58%`, `K=8: 46–50%`, `K=10: 22–40%`).

### 3. Zero-Dependency ISO C99 MCU Firmware (`edge_c/digital_dna_mcu.h`)
All three motor genes (`DNA_BASEBALL`, `DNA_BIN_SORTING`, `DNA_CLEAR_RED_BINC`) compile cleanly under `gcc -std=c99 -O2 -Wall -Wextra -Werror` with **0 warnings**, **0 heap allocations**, **2,736 B total W8A32 Flash**, **96 B persistent state SRAM** (`200 B` stack), **0.00e+00 FP32 trajectory divergence**, and **0.0034–0.0078 real-500Hz W8A32 readout MAE**.

---

## Quick Start for Reviewers & Researchers

> **Full guide (Korean & English):** [HOW_TO_RUN.md](./HOW_TO_RUN.md)

### 1. Run Interactive 3D Web Simulator (All Paper Baselines + Variable $K=1..10$ Bin-C)
```bash
git clone https://github.com/marAI-city/Digital-DNA-On-Device-Robotic-Arm-Simulator.git
cd Digital-DNA-On-Device-Robotic-Arm-Simulator/web
npm install
npm run dev
```
Open **`http://localhost:5173/`** in Chrome/Edge:
- Select any policy in **Control Policy Model (JCDE Paper Suite)**: Digital DNA (912 B), Heavy MLP-256 (284 KB), Heavy LSTM-128 (300 KB), ACT Transformer (3.12M, 0 ms / 4 ms CPU), 1D-UNet Diffusion (1.74M, 0 ms / 14 ms CPU), Classical FSM, Standard MLP (5.9K), Compact GRU (1.22K), or Cloud VLA Reference.
- In **Scenario 2 (Selective Blue-Ball Bin Pick-and-Place)**, adjust **Red Distractor Balls ($K = 1..10$)** and switch between **Single-Shot**, **1-Skill Singulation**, and **2-Skill Bin C** (solid Amber Staging Bin C rendered live in 3D).
- *(Optional)* Live PyTorch inference for ACT Transformer & 1D-UNet Diffusion runs automatically via Vite dev-server middleware (`web/scripts/heavy_policy_bridge.py`) when Python + PyTorch is available (`HEAVY_POLICY_PYTHON=/path/to/python npm run dev`). All other models run 100% client-side in WebAssembly/TypeScript.

### 2. Run Automated Physics Tests, Build, and C99 Firmware Audits
```bash
# 7 automated 500 Hz MuJoCo WASM physics & footprint tests + TypeScript/Vite build
cd web
npm test
npm run build

# Verify bit-exact FP32 & 912 B W8A32 equivalence across all 3 compiled motor genes
python ../edge_c/verify_c99_equivalence.py

# Compile & benchmark zero-dependency ISO C99 kernel (Linux / macOS / WSL)
gcc -std=c99 -O2 -Wall -Wextra -Werror ../edge_c/bench_c99_mcu.c -lm -o /tmp/bench_c99_mcu && /tmp/bench_c99_mcu
```

### 3. Reproduce Paper Benchmarks & High-DPI Figures
```bash
cd web
npx tsx scripts/jcde_revision_experiments.ts        # Matched-budget DR, latency, exact 24x24 Jacobian spectral radius
npx tsx scripts/jcde_pareto_and_scaling.ts          # n=100 Pareto frontier, 5-tier stress, K=2..10 single-shot
npx tsx scripts/jcde_eval_part2_binC.ts             # Apples-to-apples 1-Skill & 2-Skill Bin-C decluttering
npx tsx scripts/jcde_round3_diagnostics.ts          # Task 2 DR decomposition, realistic physics sweep, Clear-C W8A32 parity
node scripts/run_round3_ablation_pool.mjs           # n=100 ablations, 3-seed single-tau, 712p CTRNN, L2=0 co-design
node scripts/generate_round3_arch_figure.mjs        # Structural comparison figure (300+ DPI)
node scripts/generate_round3_ablation_figure.mjs    # Ablation & L2 quantization figure (300+ DPI)
node scripts/generate_upgrade_figures.mjs           # Pareto frontier & difficulty scaling figures (300+ DPI)
```

---

## Repository Structure
- `web/` — 500 Hz MuJoCo WASM + Three.js 3D simulator, paper baseline agents, Vitest suite, and benchmark/figure scripts.
- `edge_c/` — Zero-dependency ISO C99 firmware header (`digital_dna_mcu.h`), native benchmark (`bench_c99_mcu.c`), and Python bit-exact verifier (`verify_c99_equivalence.py`).
- `presets/` — Trained Digital DNA JSON genomes (`dna_baseball.json`, `dna_bin_sorting.json`, `dna_clear_red_binC.json`) and verified JSON benchmark logs.
- `overleaf_jcde_submission/` — JCDE Oxford University Press LaTeX manuscript (`main.tex`, `references.bib`, `cover_letter.tex`, `highlights.txt`, and 300+ DPI figures).
- `manuscript/` — Compiled `main.pdf`, `cover_letter.pdf`, `Highlights.docx`, and `JCDE_Alt_Text.docx`.
