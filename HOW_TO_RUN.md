# 🚀 Reviewer & User Quick-Start Guide (실행 및 재현 가이드)

This guide enables any reviewer or researcher to run the **21-DoF (6-DoF UR5e Arm + 15-DoF 5-Finger Hand) 500 Hz MuJoCo WASM 3D Simulator**, compare **all JCDE paper baselines live**, and verify **zero-dependency ISO C99 firmware** in under 3 minutes.

---

## Option A: Zero-Install Browser Demo (GitHub Pages)

- **Live 3D WebAssembly Simulator**: `https://marai-city.github.io/Digital-DNA-On-Device-Robotic-Arm-Simulator/`
  - Runs 100% client-side (Digital DNA, Heavy MLP-256 284 KB, Heavy LSTM-128 300 KB, Classical FSM, Standard MLP 5.9K, Compact GRU 1.2K, and Cloud VLA Latency Reference).
  - *Note*: For live **3.12M ACT Transformer** and **1.74M 1D-UNet Diffusion** PyTorch inference in the 3D viewport, use Option B (`npm run dev` local Vite PyTorch bridge).

---

## Option B: Local Full-Suite Reproduction (Windows / Linux / macOS)

### Prerequisites
- **Node.js >= 20 LTS** (`node -v`) — required for 500 Hz MuJoCo WASM simulator, unit tests, and TypeScript benchmarks.
- **Python 3.10+ & PyTorch** *(optional — only needed to run 3.12M ACT Transformer and 1.74M 1D-UNet Diffusion live via the Vite bridge or to re-verify Python C99 equivalence)*.
- **GCC (C99)** *(optional — only needed to compile and benchmark `edge_c/bench_c99_mcu.c`)*.

### Step 1: Clone & Install Dependencies
```bash
git clone https://github.com/marAI-city/Digital-DNA-On-Device-Robotic-Arm-Simulator.git
cd Digital-DNA-On-Device-Robotic-Arm-Simulator/web
npm install
```

### Step 2: Launch Interactive 3D Simulator (`http://localhost:5173/`)
```bash
npm run dev
```
Open `http://localhost:5173/` in Chrome or Edge. Once the top-right status pill turns green (**`500 Hz WASM Ready`**):

1. **Compare All Paper Models (`Control Policy Model` dropdown)**:
   - **Proposed**: `Digital DNA (728p, 912 B W8A32, 1.54 KFLOPs)`
   - **Converged Heavy Baselines (DAgger / BC)**: `Heavy MLP-256 (284 KB)`, `Heavy LSTM-128 (300 KB)`, `ACT Transformer (3.12M, 0 ms Ideal / 4 ms CPU)`, `1D-UNet Diffusion (1.74M, 0 ms Ideal / 14 ms CPU)`
   - **Classical & Matched-Budget Baselines**: `Classical Analytical FSM (0p)`, `Standard MLP (5.9K)`, `Compact GRU (1.22K)`, `Cloud VLA Reference (7B)`
2. **Test High-Density Clutter & Modular Bin-C Decluttering (Scenario 2)**:
   - Select **`2. Selective Blue-Ball Bin Pick-and-Place`**
   - Adjust **Red Distractor Balls ($K = 1..10$)** using the slider or quick buttons (`K=2`, `4`, `6`, `8`, `10`)
   - Switch **Decluttering Strategy** between **`Single-Shot`**, **`1-Skill Singul.`**, and **`2-Skill Bin C`** (adds solid Amber Staging Bin C in 3D so the robot physically clears obstructing Red balls before sorting Blue into Bin B!)
3. **Inspect Live Telemetry & Multi-Model Report**:
   - Click **`▶ Run Next Trial`**, **`⏩ Auto-Run 5 Trials`**, or **`📊 Paper Multi-Model Benchmark`**.
   - Use **`🎬 Record T1→T2 Video`** to capture `.webm` 3D simulation clips directly from the browser.

---

## Step 3: Automated Physics, C99 Firmware, and Paper Benchmark Verification

Run from the repository root or `web/` directory:

```bash
# 1) 7 Automated 500 Hz MuJoCo WASM Physics & Footprint Unit Tests (~3 s)
cd web
npm test

# 2) TypeScript Typecheck & Production Build (~2 s)
npm run build

# 3) Zero-Dependency ISO C99 Firmware Verification (3 Motor Genes: 2,736 B Total W8A32 Flash, 96 B SRAM)
python ../edge_c/verify_c99_equivalence.py
gcc -std=c99 -O2 -Wall -Wextra -Werror ../edge_c/bench_c99_mcu.c -lm -o /tmp/bench_c99_mcu && /tmp/bench_c99_mcu

# 4) Reproduce JCDE Paper Benchmarks & High-DPI Figures (Node + MuJoCo WASM)
npx tsx scripts/jcde_revision_experiments.ts          # Matched-budget DR, latency, Jacobian spectral radius
npx tsx scripts/jcde_round3_diagnostics.ts            # Task 2 DR decomposition, realistic physics sweep, Clear-C W8A32 parity
node scripts/run_round3_ablation_pool.mjs             # 100-seed ablations, 3-seed from-scratch single-tau, CTRNN, L2=0
node scripts/generate_round3_arch_figure.mjs          # Structural comparison schematic (300+ DPI)
node scripts/generate_round3_ablation_figure.mjs      # Ablation & L2 quantization figure (300+ DPI)
node scripts/generate_upgrade_figures.mjs             # Pareto frontier & difficulty scaling figures (300+ DPI)
```

---

## FAQ (자주 묻는 질문)

- **Windows PowerShell `npm` ExecutionPolicy 오류**:
  ```powershell
  Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
  ```
- **ACT Transformer / 1D-UNet Diffusion PyTorch 브리지 Python 경로 지정**:
  By default `vite.config.ts` uses `python` on `PATH` (or override with `HEAVY_POLICY_PYTHON=/path/to/python npm run dev`). PyTorch checkpoints are stored in `presets/training_checkpoints/heavy_pareto/models/`.
- **WebGL 화면이 느릴 때**: Chrome/Edge 설정에서 **하드웨어 가속(WebGL)**을 활성화하세요.
