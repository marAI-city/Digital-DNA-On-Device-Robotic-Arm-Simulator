# Digital DNA On-Device Robotic Arm Simulator (JCDE Research Testbed)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marAI-city/Digital-DNA-On-Device-Robotic-Arm-Simulator/blob/main/colab/evolve_digital_dna.ipynb)
[![Live Demo (GitHub Pages)](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0284c7?logo=github)](https://marai-city.github.io/Digital-DNA-On-Device-Robotic-Arm-Simulator/)
[![Physics](https://img.shields.io/badge/Physics-MuJoCo%20WASM%20500Hz-10b981)](https://mujoco.org/)
[![Target Journal](https://img.shields.io/badge/Target%20Journal-JCDE%20(Oxford)-f97316)](https://academic.oup.com/jcde/pages/general-instructions)

> **📘 학부 1학년도 3분 만에 따라하는 실행 가이드:** [HOW_TO_RUN.md](./HOW_TO_RUN.md)

A **zero-server, 100% client-side 3D 18-DoF Robotic Arm (6-DoF) + 4-Finger Dexterous Hand (12-DoF) simulation testbed** built on **MuJoCo WASM + Three.js**, paired with an offline **Google Colab** Digital DNA evolution & 3D video benchmarking notebook, targeting publication in the *Journal of Computational Design and Engineering (JCDE)*.

In humanoid and cobot manipulation, **the dexterous robotic hand accounts for the majority of actuators (12 of 18 DoFs = 66.7%)**. This testbed demonstrates an ultra-lightweight, non-Transformer, on-device **Digital DNA Bio-Synergy Rich Micro-Neuron** controller (**727 parameters, 5.28 KB JSON genome, 2.05 KFLOPs/step, <0.01 ms/step inference**) that controls all 18 actuators and adapts in **one shot** using physical discrepancy hints and real-time Korean/English natural-language neuromodulation—with **zero cloud APIs, zero runtime LLMs, and zero backpropagation**.

---

## JCDE Lightweighting & FLOPs Positioning (18-DoF Arm 6 + Hand 12)

| Control Model (18-DoF) | Parameters | Model Size | FLOPs / Step | Latency | Param Lightweighting vs. Baseline | FLOPs Reduction vs. Baseline | 1-Shot Adapt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **⭐ Proposed: Digital DNA (Bio-Synergy)** | **727** | **5.28 KB** | **2.05 KFLOPs** | **~0.007 ms** | **Baseline (1×)** | **Baseline (1×)** | **Yes (T1→T2)** |
| **Baseline 1: Static 3-Layer MLP (18-DoF)** | 166,674 | 651.1 KB | 332.6 KFLOPs | ~0.30 ms | **-99.56% (229×)** | **-99.38% (162×)** | No |
| **Baseline 2: Edge Diffusion / ACT (12M)** | 12.0 M | 48.0 MB | 2.40 GFLOPs | 35 ms | **-99.9939% (16,506×)** | **-99.99991% (1.17M×)** | No |
| **Baseline 3: Cloud VLA Foundation (7B)** | 7.0 B | 14.0 GB | 14.0 TFLOPs | 100 ms | **-99.99999% (9.63M×)** | **-99.99999% (6.84B×)** | Prompt-only |

---

## Verified 1-Shot Adaptation Benchmarks (MuJoCo WASM 500 Hz)

All three scenarios run on the **same self-contained 6-DoF UR5e-class cobot arm** (primitive capsules/cylinders, zero external STLs):

| Scenario | Hidden Disturbance | Trial 1 Error | Trial 2 Error (1-Shot) | Error Reduction | Additional Physical Metric |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Ballistic Baseball Catch** | Magnus spin $a_y = 3.0\,\text{m/s}^2$, $e=0.85$ | 38.80 cm | **8.38 cm** | **-78.4%** | Spin $\hat{a}_y$: $0.00 \to 2.94\,\text{m/s}^2$; Soft-catch compliance active |
| **2. Equivalent-Pendulum Slosh Cup** | Unknown payload $2.8\times$ ($1.26\,\text{kg}$) | 24.39 cm | **0.90 cm** | **-96.3%** | Max slosh $51.2^\circ \to \mathbf{6.4^\circ}$; Spills $2 \to \mathbf{0}$; Energy $28.0\,\text{J} \to \mathbf{18.5\,\text{J}}$ |
| **3. Unknown-Friction Robot Curling** | Ice surface ($\mu = 0.085$, prior $0.28$) | 66.94 cm | **3.45 cm** | **-94.8%** | Inferred $\hat{\mu} = 0.0851$; **HITL Korean hint before Trial 1: 4.39 cm** |

---

## 3D Simulation Videos (Web & Google Colab)

You can watch and record **real 3D MuJoCo physics simulation videos** directly in both environments:

1. **In the Web Simulator (GitHub Pages / Local)**:
   - Click **`🎬 Record T1→T2 Video`** to automatically reset DNA memory, run **Trial 1 (Unadapted)** → **1-Shot Adaptation** → **Trial 2 (Adapted)** in live 3D WebGL, play the recorded video inline in a modal player, and download the `.webm` clip with embedded telemetry captions.
   - Or use **`⏺ Rec / ⏹ Stop`** to record custom HITL natural-language experiments.
2. **In Google Colab (`colab/evolve_digital_dna.ipynb`, Section 5)**:
   - Runs official Python `mujoco` 3D offscreen rendering (`EGL`) on the exact same 6-DoF UR5e arm and renders **side-by-side 3D comparison videos (Left: Trial 1 vs. Right: Trial 2)** directly inside Colab cells via `mediapy.show_video(...)`, plus an optional live interactive `IFrame`.
3. **Pre-Recorded 3D Demo Clips (`videos/`)**:
   - `videos/01_baseball_catch_t1_vs_t2.webm` — Magnus spin interception & soft catch (`36.1 cm → 8.4 cm`)
   - `videos/02_slosh_cup_t1_vs_t2.webm` — Equivalent-pendulum slosh cup (`51.2° spill → 6.4° zero-spill`, `0.9 cm` error)
   - `videos/03_robot_curling_t1_vs_t2.webm` — Ice friction deduction (`66.9 cm → 4.0 cm` bullseye)

| Scenario 1: Baseball Catch (T2) | Scenario 2: Slosh Cup (T2) | Scenario 3: Robot Curling (T2) |
| :---: | :---: | :---: |
| ![Baseball Catch](videos/01_baseball_catch_t1_vs_t2_preview.png) | ![Slosh Cup](videos/02_slosh_cup_t1_vs_t2_preview.png) | ![Robot Curling](videos/03_robot_curling_t1_vs_t2_preview.png) |

---

## Repository Layout

```text
├── README.md
├── schemas/
│   └── dna_schema.json              # Strict JSON Schema contract for custom dna.json drop-in
├── presets/
│   ├── dna_baseball.json            # Pre-evolved Digital DNA genome (727 params, 5.28 KB)
│   ├── dna_slosh_cup.json           # Pre-evolved Digital DNA genome (727 params, 5.27 KB)
│   └── dna_curling.json             # Pre-evolved Digital DNA genome (727 params, 5.26 KB)
├── web/                             # 100% Client-Side Vite + TypeScript + MuJoCo WASM + Three.js
│   ├── public/mujoco/               # Self-hosted MuJoCo WASM runtime (relative base path safe)
│   ├── src/
│   │   ├── physics/                 # mjcfBuilder.ts (6-DoF UR5e), mujocoEngine.ts (500 Hz)
│   │   ├── scenarios/               # baseballCatch.ts, sloshCupTransport.ts, robotCurling.ts
│   │   ├── models/                  # digitalDnaAgent.ts, baselineMlpAgent.ts, vlaLatencyAgent.ts
│   │   ├── nlp/                     # lightweightCodec.ts (Zero-API Ko/En neuromodulation + NPC inquiry)
│   │   ├── render/                  # sceneRenderer.ts (Three.js Z-up synced renderer)
│   │   ├── sim/                     # simulationController.ts
│   │   └── ui/                      # dashboard.ts, telemetryCharts.ts, styles.css
│   └── tests/                       # Vitest unit & physics verification suite
├── colab/
│   └── evolve_digital_dna.ipynb     # Offline Digital DNA evolution, exporter & JCDE plots
└── .github/workflows/deploy.yml     # Automated GitHub Pages build & deployment
```

---

## Local Development & Verification

```bash
cd web
npm install
npm run dev        # Local dev server at http://localhost:5173
npm test           # Run Vitest unit + real MuJoCo WASM 1-shot verification
npm run build      # Production build (dist/) with relative paths (base: './')
npm run preview    # Preview production build locally
```

## Deploying to GitHub Pages

1. Push this repository to `https://github.com/marAI-city/Digital-DNA-On-Device-Robotic-Arm-Simulator` (default branch `main`).
2. In GitHub **Settings → Pages**, set **Source** to **GitHub Actions**.
3. Every push to `main` automatically runs tests, builds `web/dist`, and deploys to GitHub Pages via `.github/workflows/deploy.yml`.

## Offline Evolution in Google Colab

Click the **Open in Colab** badge at the top to run `colab/evolve_digital_dna.ipynb`, evolve custom Digital DNA genomes offline, export a schema-compliant `dna_genome.json`, and drag-and-drop it directly into the web simulator.
