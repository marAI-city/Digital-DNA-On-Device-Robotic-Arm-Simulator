# Digital DNA On-Device 21-DoF Dexterous Robotic Arm + Human 5-Finger Hand Simulator (JCDE Research Testbed)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marAI-city/Digital-DNA-On-Device-Robotic-Arm-Simulator/blob/main/colab/evolve_digital_dna.ipynb)
[![Live Demo (GitHub Pages)](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0284c7?logo=github)](https://marai-city.github.io/Digital-DNA-On-Device-Robotic-Arm-Simulator/)
[![Physics](https://img.shields.io/badge/Physics-MuJoCo%20WASM%20500Hz-10b981)](https://mujoco.org/)
[![Edge MCU](https://img.shields.io/badge/Edge%20C99-761B%20INT8%20%7C%20168B%20SRAM-8b5cf6)](./edge_c/digital_dna_mcu.h)
[![Target Journal](https://img.shields.io/badge/Target%20Journal-JCDE%20(Oxford)-f97316)](https://academic.oup.com/jcde/pages/general-instructions)

> **📘 실행 가이드:** [HOW_TO_RUN.md](./HOW_TO_RUN.md)

A **zero-server, 100% client-side 500 Hz MuJoCo WASM + Three.js 3D research testbed** and **zero-dependency C99 edge MCU firmware suite** targeting the *Journal of Computational Design and Engineering (JCDE)*.

The robot is a **21-DoF UR5e Cobot Arm (6 DoF) + Anatomical 5-Finger Human-Like Hand (15 DoF = 71.4% hand actuators)** with **zero paddle discs and zero weld/magnet cheats**. An ultra-lightweight, dual-timescale continuous-time micro-neuron controller (**Digital DNA: 761 parameters, 6.18 KB JSON / 3.04 KB FP32 / 761 B INT8 Flash, 168 B static SRAM, 2.18 KFLOPs/step, ~0.005 ms/step**) is trained via **Bio-Inspired Spatio-Physical Guidance (`SPG-NES`)** and verified across **two fundamentally different dexterous manipulation tasks**:

1. **Task 1 (High-Speed Multi-Directional Dynamic Interception)**: Bare-hand 5-finger wide-envelope randomized 3D diagonal curveball (`58 × 30 cm` catch window, `±46 cm` thrower origin, `vy ≠ 0`, per-trial randomized) **grab + `+10 cm` lift + `110°` wrist-roll active control ownership test**.
2. **Task 2 (Quasi-Static Selective Manipulation with Solid Bin Walls)**: **Color-selective bin pick-and-place** — pick ONLY the **Blue** ball from a per-trial randomized full-bin (`±7.2 cm` Blue, `±10.2 cm` 2 Red distractors) Source Bin A with 5 fingers under **100% solid finger-vs-bin wall/floor collisions (`conaffinity="3"`)**, lift clear over walls, and open-release into Target Bin B while leaving both Red distractors untouched in Bin A.

> **Explicit System Boundary**: Upstream vision-based object detection is held identical across all compared control policies. Rather than ignoring perception error, we explicitly inject **0 / 5 / 10 / 15 mm (and 0–15 cm/s)** Gaussian vision estimation noise both in offline benchmarks and live in the interactive Web UI.

---

## 1. Fair 7-Model Dual-Task Comparison (20 Unseen Randomized Seeds Each)

All 7 models share the **exact same 18D spatio-physical observations, 21-DoF motor decoder, 500 Hz MuJoCo contact physics, and matched rollout budget** (`2,805` rollouts for Task 1, `3,366` rollouts for Task 2).

| Control Policy Model | Params | Size | FLOPs/step | Inf (ms) | **Task 1: Wide Baseball (Unseen 20)** | **Task 1 Energy** | **Task 2: Wide Solid-Bin (Unseen 20)** | **Task 2 Energy** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Proposed: Digital DNA + SPG-NES (Adaptive Closed-Loop)** | **761** | **6.15 KB** *(761 B INT8)* | **2,176** | **0.002** | **20/20 (100.0%)** *(3-seed: 90.0±4.1%)* | **79.72 J** | **18/20 (90.0%)** *(3-seed: 80.0±8.2%)* | **69.21 J** |
| 2. Classical: Analytical Bio-Impedance / FSM | 0 | 0 KB | 850 | 0.003 | 0/20 (0.0%) | 49.79 J | 4/20 (20.0%) *(10% @ Severe DR)* | 76.58 J |
| 3. Recurrent: Compact GRU + SPG-NES | 1,220 | 4.77 KB | 3,096 | 0.005 | 0/20 (0.0%) | 57.30 J | 4/20 (20.0%) | 36.29 J |
| 4. Compact FF: Compact MLP + SPG-NES | 1,256 | 4.91 KB | 3,096 | 0.004 | 15/20 (75.0%) | 86.26 J | 8/20 (40.0%) | 56.55 J |
| 5. Large FF: Standard MLP + SPG-NES | 5,896 | 23.03 KB | 12,296 | 0.014 | 12/20 (60.0%) | 92.45 J | 0/20 (0.0%) | 55.42 J |
| 6. True Gradient RL: Standard MLP + PPO-Clip (GAE + Backprop) | 5,896 | 23.03 KB | 12,296 | 0.011 | 0/20 (0.0%) | 33.72 J | 4/20 (20.0%) | 22.72 J |
| 7. Ablation: Digital DNA + Sparse RL | 761 | 6.18 KB | 2,176 | 0.003 | 6/20 (30.0%) | 65.06 J | 6/20 (30.0%) | 57.05 J |

![Fig. 1: 7-Model Dual-Task Comparison](figures/fig1_7model_pareto_dual_task.png)

---

## 2. Sim-to-Real Combined Domain Randomization & Control Latency Sensitivity

Testing simultaneous real-world physical mismatches (**+25–40% ball mass**, **0.65–0.75× contact friction**, **0.85–0.90× motor gain**, and **10–15 mm / 10–15 cm/s vision noise**):

| Task | Combined Sim-to-Real Regime | **Digital DNA (761p)** | DNA Energy | Classical FSM (0p) | FSM Energy | Standard MLP (5.9K) |
|---|---|---:|---:|---:|---:|---:|
| **Task 1 (Wide Multi-Dir Baseball)** | Nominal (1.0× / 0 mm) | **20/20 (100%)** | **79.72 J** | 0/20 (0%) | 49.79 J | 12/20 (60%) |
| **Task 1 (Wide Multi-Dir Baseball)** | Moderate DR (+25%m, 0.75f, 0.9g, 10mm) | **20/20 (100%)** | **91.68 J** | 0/20 (0%) | 57.03 J | 12/20 (60%) |
| **Task 1 (Wide Multi-Dir Baseball)** | Severe DR (+40%m, 0.65f, 0.85g, 15mm) | **20/20 (100%)** | **96.43 J** | 0/20 (0%) | 59.61 J | 12/20 (60%) |
| **Task 2 (Wide Solid-Bin Sorting)** | Nominal (1.0× / 0 mm) | **18/20 (90%)** *(+70%p vs FSM!)* | **69.21 J** | 4/20 (20%) | 76.58 J | 0/20 (0%) |
| **Task 2 (Wide Solid-Bin Sorting)** | Moderate DR (+25%m, 0.75f, 0.9g, 10mm) | **18/20 (90%)** *(+90%p vs FSM!)* | **69.35 J** | 0/20 (0%) | 73.28 J | 0/20 (0%) |
| **Task 2 (Wide Solid-Bin Sorting)** | Severe DR (+40%m, 0.65f, 0.85g, 15mm) | **18/20 (90%)** *(+80%p vs FSM!)* | **69.14 J** | 2/20 (10%) | 76.81 J | 0/20 (0%) |

*\*All 3 models evaluated identically on the wide multi-directional Baseball (`58 × 30 cm`, `vy ≠ 0`) and wide full-bin Solid-Wall Sorting (`±7.2 cm`, `conaffinity="3"`) test suites.*

| Fig. 2: Sim-to-Real Domain Randomization | Fig. 3: 500 Hz Control Latency Sensitivity |
| :---: | :---: |
| ![Sim-to-Real DR](figures/fig2_sim2real_and_noise_robustness.png) | ![Latency Sensitivity](figures/fig3_latency_energy_stability.png) |

---

## 3. Zero-Dependency C99 Edge MCU Firmware & Lossless 761-Byte INT8 Quantization

Exported directly to [`edge_c/digital_dna_mcu.h`](./edge_c/digital_dna_mcu.h) (`digital_dna_step_f32` & `digital_dna_step_i8`, zero `malloc`, **`sizeof(DigitalDnaState) = 96 B`** / **200 B total static stack incl. I/O buffers**), verified both bit-exact in Python ([`edge_c/verify_c99_equivalence.py`](./edge_c/verify_c99_equivalence.py), `MaxFP32TrajDiff = 0.00e+00`) and natively compiled under **`gcc -std=c99 -O2 -Wall -Wextra -Werror`** ([`edge_c/bench_c99_mcu.c`](./edge_c/bench_c99_mcu.c), **0 warnings**, `.bss = 8 B`, **`0.314–0.325 µs/step` host native FP32**, identical `INT8_MAE = 0.0043 / 0.0049`):

| Task | Precision | Flash Weights | State / Total SRAM | **Unseen 20 Accuracy** | Mean Energy | Native C99 (Host) / Cortex-M4F Est. |
|---|---|---:|---:|---:|---:|---|
| **Task 1 (Wide Baseball)** | FP64 / **FP32 (C99)** / **INT8 PTQ** | 6,088 B / **3,044 B** / **761 B** | **96 B / 200 B** | **100% / 100% / 100% (Lossless!)** | 79.72 / 79.72 / **79.62 J** | **0.325 µs (x86_64 C99) / ~18 µs (M4F)** |
| **Task 2 (Wide Solid-Bin Sorting)** | FP64 / **FP32 (C99)** / **INT8 PTQ** | 6,088 B / **3,044 B** / **761 B** | **96 B / 200 B** | **90% / 90% / 90% (Lossless!)** | 69.21 / 69.21 / **69.40 J** | **0.314 µs (x86_64 C99) / ~18 µs (M4F)** |

![Fig. 4: Edge MCU Quantization](figures/fig4_edge_mcu_quantization_footprint.png)

---

## 4. 3D Simulation Videos & Live Previews (`videos/`)

| Task 1: 21-DoF 5-Finger Multi-Dir Baseball Grab + 110° Roll (`100%` Unseen) | Task 2: Wide Solid-Bin Blue Pick-and-Place (`90%` Unseen, `69.2 J`) |
| :---: | :---: |
| ![Baseball Grab](videos/01_baseball_catch_t1_vs_t2_preview.png) | ![Bin Sorting](videos/02_bin_sorting_blue_pick_and_place_preview.png) |

- Training progression clips (`Ep 1 → Converged`): `videos/training_progress/` & `videos/training_progress_bin_sorting/`.

---

## 5. Quick Start & Verification

```bash
# 1) Web Simulator & 7 MuJoCo Physics Verification Tests
cd web
npm install
npm test           # Runs 7 Vitest + real 500 Hz MuJoCo WASM physics tests
npm run build      # TypeScript check + production build (dist/)
npm run dev        # Interactive 3D simulator (includes live 0-15 mm Vision Noise slider!)

# 2) Verify C99 Edge MCU FP32 & 761-Byte INT8 Bit-Exact Equivalence (Python + Native GCC C99)
python ../edge_c/verify_c99_equivalence.py
gcc -std=c99 -O2 -Wall -Wextra -Werror ../edge_c/bench_c99_mcu.c -lm -o bench_c99_mcu && ./bench_c99_mcu

# 3) Regenerate 300-DPI JCDE Paper Figures (SVG + PNG)
node scripts/generate_jcde_figures.mjs
```
