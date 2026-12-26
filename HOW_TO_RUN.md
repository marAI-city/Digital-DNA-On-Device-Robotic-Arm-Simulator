# 🚀 Quick-Start & Reproduction Guide (실행 및 재현 가이드)

This guide enables any researcher or user to run the **21-DoF (6-DoF UR5e Arm + 15-DoF 5-Finger Hand) 500 Hz MuJoCo WASM 3D Simulator**, compare **all baseline policies live**, and verify **zero-dependency ISO C99 firmware** in under 3 minutes.

---

## Option A: Zero-Install Browser Demo (GitHub Pages)

- **Live 3D WebAssembly Simulator**: `https://marai-city.github.io/Digital-DNA-On-Device-Robotic-Arm-Simulator/`
  - Runs 100% client-side (Digital DNA, Heavy MLP-256 284 KB, Heavy LSTM-128 300 KB, Classical FSM, Standard MLP 5.9K, Compact GRU 1.2K, and Cloud VLA Latency Reference).
  - *Note*: For live **3.12M ACT Transformer** and **1.74M 1D-UNet Diffusion** PyTorch inference in the 3D viewport, use Option B (`npm run dev` local Vite PyTorch bridge).

---

## Option B: Local Full-Suite Reproduction (Windows / Linux / macOS)

### Prerequisites
- **Node.js >= 20 LTS** (`node -v`) — required for the 500 Hz MuJoCo WASM simulator, unit tests, and TypeScript benchmarks.
- **Python 3.10+ & PyTorch** *(optional — only needed to run 3.12M ACT Transformer and 1.74M 1D-UNet Diffusion live via the Vite bridge or re-verify Python C99 equivalence)*.
- **GCC (C99)** and **ARM GNU Toolchain (`arm-none-eabi-gcc`)** *(optional — for host C99 timing and STM32 Cortex-M4F/M7 ELF cross-compilation)*.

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

1. **Compare Control Policies (`Control Policy Model` dropdown)**:
   - **Proposed**: `Digital DNA (728p, 912 B W8A32, 1.54 KFLOPs)`
   - **Heavy Baselines**: `Heavy MLP-256 (284 KB)`, `Heavy LSTM-128 (300 KB)`, `ACT Transformer (3.12M, 0 ms Ideal / 4 ms CPU)`, `1D-UNet Diffusion (1.74M, 0 ms Ideal / 14 ms CPU)`
   - **Classical & Compact Baselines**: `Classical Analytical FSM (0p)`, `Standard MLP (5.9K)`, `Compact GRU (1.22K)`, `Cloud VLA Reference (7B)`
2. **Test High-Density Clutter & Modular Bin-C Decluttering (Scenario 2)**:
   - Select **`2. Selective Blue-Ball Bin Pick-and-Place`**
   - Adjust **Red Distractor Balls ($K = 1..10$)** using the slider or quick buttons (`K=2`, `4`, `6`, `8`, `10`)
   - Switch **Decluttering Strategy** between **`Single-Shot`**, **`1-Skill Singul.`**, and **`2-Skill Bin C`**
3. **Inspect Live Telemetry & Multi-Model Report**:
   - Click **`▶ Run Next Trial`**, **`⏩ Auto-Run 5 Trials`**, or **`📊 Multi-Model Benchmark`**.

---

## Step 3: Automated Physics, C99 Firmware, and Benchmark Verification

```bash
# 1) 7 Automated 500 Hz MuJoCo WASM Physics & Footprint Unit Tests (~3 s)
cd web
npm test

# 2) TypeScript Typecheck & Production Build (~2 s)
npm run build

# 3) Zero-Dependency ISO C99 Firmware & ARM Cortex-M4F/M7 Cross-Compilation
python scripts/bench_verify_c99.py
python scripts/task8_arm_compile_all.py

# 4) Re-Verify 10-Seed Statistical & Exact Permutation Audits from Archived JSON Logs (~5 s)
python scripts/task8_10seed_stats_and_perm.py
python scripts/task8_master_report.py

# 5) Reproduce Full 10-Seed Matched-Budget Pipeline & Single-tau Teacher Suite (Resumable)
node scripts/run_task8_10seed_pipeline.mjs --workers=12
npx tsx scripts/task8_dropout_nol2_and_linear_diag.ts
npx tsx scripts/task8_collect_single_tau_demos.ts
python scripts/task8_train_single_tau_heavy.py
npx tsx scripts/task8_eval_single_tau_heavy.ts
```

---

## FAQ (자주 묻는 질문)

- **Windows PowerShell `npm` ExecutionPolicy 오류**:
  ```powershell
  Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
  ```
- **ACT Transformer / 1D-UNet Diffusion PyTorch 브리지 Python 경로 지정**:
  By default `vite.config.ts` uses `python` on `PATH` (or override with `HEAVY_POLICY_PYTHON=/path/to/python npm run dev`).
- **WebGL 화면이 느릴 때**: Chrome/Edge 설정에서 **하드웨어 가속(WebGL)**을 활성화하세요.
