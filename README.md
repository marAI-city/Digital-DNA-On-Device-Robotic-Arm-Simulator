# Kilobyte-Scale Learned Controllers for Simulated Dexterous Manipulation: A Matched-Budget Comparison

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Live 3D WebAssembly Demo](https://img.shields.io/badge/Interactive_3D_Demo-GitHub_Pages-brightgreen)](https://marai-city.github.io/Digital-DNA-On-Device-Robotic-Arm-Simulator/)

Official simulation codebase, 21-DoF MuJoCo models, 10-seed matched-budget checkpoints and raw JSON evaluation logs, zero-dependency ISO C99 firmware, ARM Cortex-M4F/M7 cross-compilation harnesses, and interactive 3D WebAssembly testbed for:

> **Kilobyte-Scale Learned Controllers for Simulated Dexterous Manipulation: A Matched-Budget Comparison**  
> Sooyoung Jang, Sungpil Woo\*, Ahyun Lee\* (Hanbat National University)

> **Log-key provenance note:** `DNA` / `full_dna` identifiers in archived checkpoint filenames, C99 symbol names, and raw JSON logs refer to the **`Dual-τ`** controller in the paper.

---

## 1. Interactive 3D WebAssembly Simulator

Run the live 500 Hz 21-DoF MuJoCo WebAssembly testbed directly in any desktop browser (no installation required):

- **Live Web Demo**: https://marai-city.github.io/Digital-DNA-On-Device-Robotic-Arm-Simulator/
- **Note on heavy baselines in the browser**: Compact kilobyte-scale policies, tuned FSMs, and JS-exported heavy MLP-256 / LSTM-128 execute directly in the browser via WebAssembly. PyTorch-backed generative baselines (`ACT Transformer 3.12M` and `1D-UNet Diffusion 1.74M`) require running the local Vite dev server (`npm run dev` inside `web/`) with Python + PyTorch available (set `HEAVY_POLICY_PYTHON` or `PYTHON_BIN` if using a virtual environment).

---

## 2. Headline Verified Results (`n = 10` Seeds × 6 Architectures × 2 Tasks = 120 Runs; `n = 500` Held-Out Tests)

Every number below is audited directly against raw JSON logs under `presets/training_checkpoints/matched_stage2/`.

### 2.1 Matched 10-Seed Comparison (5,520 Rollouts/Run, Strictly Disjoint Validation Selection)

| Architecture (W8A32 Struct) | T1 Mean ± SD (Conv.) | T1 *V*<sub>val</sub> (N/DR) | T2 Mean ± SD (Conv.) | T2 *V*<sub>val</sub> (N/DR) | ARM M4F ELF (1 / 10 Skills) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero / Constant Scaffold (0 B) | 0.0 / 0.0% | 0.0 / 0.0% | 0.0 / 0.0% | 0.0 / 0.0% | — |
| Classical FSM (Validation-Tuned) | — | 0.0 / 0.0% | — | 36.4 / 7.8% | — |
| **Static Linear-152 (180 B)** | **55.5 ± 48.1%** (6/10) | 90.6 / 90.0% | 51.6 ± 27.7% (7/10) | 74.8 / 53.4% | **2.69 / 4.27 KiB** |
| **Matched CTRNN (844 B)** | 52.0 ± 45.1% (6/10) | 93.4 / 73.2% | 49.4 ± 20.7% (5/10) | 59.0 / 66.0% | **3.62 / 11.04 KiB** |
| **Single-τ (912 B)** | 26.4 ± 43.0% (3/10) | **95.4 / 93.8%** | 49.5 ± 25.4% (5/10) | 81.4 / **78.2%** (44.4 J) | **3.89 / 11.91 KiB** |
| **Dual-τ (912 B)** | 26.2 ± 42.3% (3/10) | 93.2 / 90.8% | 49.1 ± 23.3% (4/10) | 76.0 / 73.4% | **3.89 / 11.91 KiB** |
| **Dual-τ without L<sub>2</sub> (912 B)** | 25.5 ± 41.3% (3/10) | 90.0 / 77.0% | **66.4 ± 18.6%** (9/10) | **82.2** / 69.6% | **3.89 / 11.91 KiB** |
| **Compact MLP (1,436 B)** | 44.4 ± 47.0% (5/10) | 94.2 / 89.2% | 32.2 ± 17.6% (2/10) | 54.4 / 80.8% | **4.13 / 16.75 KiB** |
| Heavy MLP-256 (72.7K, INT8 72.5 KiB) | — | DT: 84.0/81.4% · ST: 95.4/94.0% | — | DT: 77.4/60.2% · ST: 82.8/78.6% | **75.29 / 728.07 KiB** |

- **Exact 10-vs-10 permutation tests** (C(20, 10) = 184,756 partitions across 60 unordered pairs): `1/60` pairs reaches Holm-adjusted significance within its 15-pair family (`Dual-τ without L_2` vs. `Compact MLP` on Task 2 Nominal, `+34.2 pp`, `p_exact = 0.000942`, `p_holm15 = 0.014` [`0.0141`]), and none remains significant across all 60 tests (`p_holm60 = 0.057` [`0.0565`]); all other `59/60` pairs have `p_exact >= 0.0615`.
- **Teacher-quality comparison (`Dual-τ` vs. `Single-τ` teacher)**: Retraining `MLP-256`, `LSTM-128`, `ACT (3.12M)`, and `1D-UNet Diffusion (1.74M)` on the stronger `Single-τ` teacher (`s606` T1 `95.4%` / `s202` T2 `81.4%`) instead of the weaker `Dual-τ` teacher (`s101` T1 `81.4%` — weaker than both `Dual-τ` `s606` `93.2%` and `Single-τ` `s606` `95.4%` — and `s202` T2 `77.0%`) lifts catching by `+11.4` to `+30.6 pp` (`95.4–97.0%` Nom, `92.4–96.8%` DR), eliminates the `-17.2 pp` 14 ms CPU diffusion latency drop (`96.2% → 96.6%`), and lifts `60–100 ms` visual dropout retention from `62–65%` to `96.0–96.4%`—reflecting **teacher quality** rather than isolating teacher architecture.
- **Two-seed robustness flips & same-seed clutter comparison**: Equal validation scores do not guarantee robustness—two `40/40` `Single-τ` seeds (`s202` vs. `s606`) caught `84%` vs. `1%` of Tier 3 OOD throws and `44.5%` vs. `73.5%` under combined realistic physics. In dense clutter (`K = 2..10`), comparing Two-Skill Bin-C staging (Sort-B seed 202) against same-seed `Dual-τ` Retry-Only (seed 202; primary `80/74/56/34/22%`, strict `80/56/42/18/6%`) shows no detected primary-success advantage at any `K` (all 5-level Holm `p = 1.00`), lower strict containment at `K = 6` (`16%` vs. `42%`, Holm `p = 0.0049`), and a non-significant `K = 8` difference after correction (`4%` vs. `18%`, Holm `p = 0.16`).
- **W8A32 post-training quantisation (`n = 10` seeds × 4 families = 80 runs)**: 10-seed mean shifts remain within `[-0.80, +0.82] pp` across all four quantised families.
- **Host C99 & ARM Cortex-M4F/M7 audit**: Zero-dependency ISO C99 executes in `0.39 µs/step` on desktop Intel Core i5-14500 (host timing must not be equated with physical MCU latency). Physical STM32 DWT cycle-counter benchmarking (`edge_c/stm32_dwt_benchmark.c`) remains pending hardware board access.

---

## 3. Repository Structure

- `web/src/` — 500 Hz MuJoCo WebAssembly engine, 21-DoF UR5e + five-finger hand MJCF builder, shared 18D observation encoder & 21-DoF operational-space impedance/synergy decoder, and React/Three.js interactive viewer.
- `web/scripts/` — Reproducible training, evaluation, ARM compilation, and statistical verification scripts:
  - `bench_common_trainer.ts` & `matched_stage2_train.ts` — Identical two-stage SPG-NES trainers with runtime disjoint seed-partition guards (`assertDisjointSeedPartitions`).
  - `run_task8_10seed_pipeline.mjs` — Resumable 10-seed Stage-1 → Stage-2 → `n=500` evaluation pipeline.
  - `matched_stage2_eval.ts` & `task8_10seed_stress_and_dropout.ts` — Held-out `n=500` test, realistic physics (`n=200`), latency FIFO/ZOH (`n=200`), 5-tier OOD, dense clutter (`K=2..10`), and visual frame-dropout evaluators.
  - `task8_collect_single_tau_demos.ts`, `task8_train_single_tau_heavy.py`, `task8_eval_single_tau_heavy.ts` — Controlled `Single-τ` teacher imitation suite.
  - `task8_dropout_nol2_and_linear_diag.ts` — `Dual-τ without L_2` dropout and `Linear-152` per-step trajectory failure-mode diagnostic.
  - `task8_arm_compile_all.py` — Official `arm-none-eabi-gcc 13.3.1` Cortex-M4F/M7 linked ELF size benchmark across all five policy families.
  - `task8_10seed_stats_and_perm.py` & `task8_master_report.py` — Exact 184,756-partition 10-vs-10 permutation tests, Tango (1998) paired score non-inferiority tests, and exact paired McNemar audits.
- `edge_c/` — Zero-dependency ISO C99 kernels, `stm32_dwt_benchmark.c`, `stm32_compact_elf_benchmark.c`, and `BUILD_STM32.md`.
- `presets/training_checkpoints/matched_stage2/` — All 120 frozen Stage-2 checkpoints (`checkpoints/`), 120 `n=500` held-out evaluation shards (`eval_shards/`), stress/dropout/teacher/ARM JSON logs, `Single-τ`-taught PyTorch checkpoints (`single_tau_heavy_models/`), and `PROTOCOL.md`.

---

## 4. Reproducing Results Locally

### 4.1 Prerequisites
- Node.js `>= 20` and npm
- Python `>= 3.10` with `numpy` (plus `torch` with CUDA/CPU for heavy baseline training/inference)
- Optional: GNU Arm Embedded Toolchain (`arm-none-eabi-gcc 13.3.1`) for Cortex-M4F/M7 cross-compilation

```bash
cd web
npm install
```

### 4.2 Run the Interactive 3D Web Simulator
```bash
cd web
npm run dev
# Open http://localhost:5173 in your browser
```

### 4.3 Re-Verify Statistical & Permutation Audits from Archived Raw JSON Logs (~5 seconds)
```bash
python web/scripts/task8_10seed_stats_and_perm.py
python web/scripts/task8_master_report.py
```

### 4.4 Re-Run Host C99 & ARM Cortex-M4F/M7 Cross-Compilation Audits
```bash
python web/scripts/bench_verify_c99.py
python edge_c/verify_c99_equivalence.py
python web/scripts/task8_arm_compile_all.py
```

### 4.5 Re-Train & Evaluate from Scratch (Resumable)
```bash
cd web
node scripts/run_task8_10seed_pipeline.mjs --workers=12
npx tsx scripts/task8_dropout_nol2_and_linear_diag.ts
npx tsx scripts/task8_collect_single_tau_demos.ts
python scripts/task8_train_single_tau_heavy.py
npx tsx scripts/task8_eval_single_tau_heavy.ts
```

---

## 5. Funding

This research was supported by Hanbat National University in 2026. This work was supported by the National Research Foundation of Korea (NRF) grant funded by the Korea government (MSIT) (No. RS-2026-25591884).

---

## 6. License

This project is released under the [MIT License](LICENSE).
