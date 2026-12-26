# Matched Stage-2 & Fresh Evaluation Experimental Protocol (`matched_stage2`)

**Status:** Draft for approval prior to execution (Gate 1).  
**Output Directory:** `presets/training_checkpoints/matched_stage2/` (strictly separate from `presets/training_checkpoints/benchmark_suite/`; zero existing files overwritten).  
**Scope Constraint:** Pragmatic 5-seed matched-protocol scope. Do NOT expand to 10 seeds, do NOT run independent million-rollout PPO/SAC heavy training, and do NOT substitute emulator timings for physical STM32 hardware.

---

## 1. Objectives
1. Eliminate the Stage-2 rollout-budget asymmetry (2,280 additional DR-refinement rollouts previously applied only to `full_dna`) by running **identical Stage-2 DR refinement across all 6 compact architectures and all 5 Stage-1 seeds** (`6 x 5 x 2 = 60` runs).
2. Increase statistical precision on completely untouched held-out test partitions (**`n = 500` fresh seeds/task**) to separate architecture effects from finite-sample episode noise while reporting **5-seed Mean ± Sample SD (`N-1`)**, all 5 individual seed values, and `# converged seeds` as the primary comparison.
3. Evaluate **`Static Linear-152`** and **`Compact MLP`** across all robustness regimes (realistic physics sensitivity, control-loop latency, 5-tier OOD dynamic stress, and dense clutter scaling) so the full sub-kilobyte spectrum is compared apples-to-apples.
4. Run a compact **partial-observability boundary test** (zero-shot intermittent visual frame dropout / brief occlusion hold) to test objectively whether continuous-time somatic filtering (`tau_m`) and eligibility memory (`h_t`) yield measurable robustness gains over memoryless linear/MLP policies when visual sensing drops intermittently.

---

## 2. Strictly Disjoint Seed Partitions
All scripts will extend `SEED_PARTITIONS` and enforce runtime verification via `assertDisjointSeedPartitions()`:

| Partition | Task 1 (Catching) | Task 2 (Bin Sorting) | Usage |
|---|---|---|---|
| Stage-1 & Stage-2 Training Pool | `16001..19999` | `26001..29999` | Training batches & fixed training anchors only |
| Validation Set `V_val` (20 seeds × 2 regimes) | `41001..41020` | `42001..42020` | Checkpoint selection ONLY (Nominal + Moderate DR = 40 episodes) |
| Heavy-Baseline Demo Pool | `31001..33500` | `31001..33500` | Teacher demonstrations only |
| Existing Main Test Set (`n = 100`) | `50001..50100` | `60001..60100` | Preserved untouched for reference |
| **New Fresh Main Test Set (`n = 500`)** | **`70001..70500`** | **`80001..80500`** | **Evaluated ONCE after all 60 Stage-2 checkpoints are frozen** |
| Stress / Clutter Test Suites | `55001..55500` | `65001..65100` | OOD 5-tier dynamic stress (`n = 100`/tier) & clutter (`K = 2..10`) |

---

## 3. Experimental Pipeline & Script Separation

### 3.1 Stage-2 Generalized Trainer (`web/scripts/matched_stage2_train.ts`)
- **Architectures (6):** `linear_152` (152 params), `compact_mlp` (1,256 params), `full_dna` (728 active / 696 learnable), `single_tau` (`tau_m = 2 ms`, 696 learnable), `no_l2` (`lambda = 0`, 696 learnable), `ctrnn` (uniform `tau_m = 10 ms`, no `h_t`, 696 learnable).
- **Seeds (5 per architecture per task):** All 5 frozen Stage-1 checkpoints (`seeds = {101, 202, 303, 404, 505}`) loaded from `benchmark_suite/p0_shards/`. Failed Stage-1 seeds are included without cherry-picking.
- **Identical Hyperparameters:** 35 generations, `P = 8` (`POP = 16`), 50% Moderate-DR episodes, identical `sigma`, `lr`, weight clamp `[-10, 10]`, exact budget **2,280 rollouts/run** (`lambda = 0` ONLY for `no_l2`). Checkpoint selection uses ONLY `V_val` (20 seeds × 2 regimes = 40 episodes).
- **Pre-Launch Equivalence Verification Gate:** Before running the full 60-run batch, run `full_dna` on Stage-1 seed 101 (Task 1) and seed 202 (Task 2) and confirm exact numerical reproduction of existing `stage2_refine_baseball_summary.json` (`bestVal40 = 35`, `bestValScore = 54.608`) and `stage2_refine_bin_sorting_summary.json` (`bestVal40 = 28`, `bestValScore = 156.766`).
- **Artifacts Saved:** All 60 frozen checkpoints, per-generation validation curves, seed metadata, and git commit hash saved under `presets/training_checkpoints/matched_stage2/checkpoints/`. No test seeds are loaded or referenced in this script.

### 3.2 Fresh Untouched Test Evaluation (`web/scripts/matched_stage2_eval.ts`)
Executed strictly **after** all 60 Stage-2 checkpoints are frozen:
1. **Main `n = 500` Evaluation (`70001..70500` & `80001..80500`):**
   - Evaluate all 60 frozen Stage-2 compact models (Nominal & Severe DR) + all converged heavy baselines (`MLP-256`, `LSTM-128`, `ACT 0ms/4ms`, `Diffusion 0ms/14ms`) + `Tuned FSM` + `Zero/Constant`.
   - Primary metric: **5-seed Mean ± Sample SD (`N-1`)**, all 5 individual seed accuracies, and `# converged seeds` (defined prespecified as Nominal accuracy `>= 50%`). Secondary metric: `V_val`-selected representative accuracy (with explicit note that per-episode Wilson CIs capture episode variance only, not training-seed variance).
2. **Full Robustness Spectrum for `Static Linear-152` & `Compact MLP`:**
   - Evaluate `V_val`-selected Stage-2 `Static Linear-152`, `Compact MLP`, and `Full DNA` (plus `Single-tau` if competitive) across:
     - Realistic physics sensitivity sweep (`mu_eff in {1.5, 1.0, 0.8, 0.6}`, `+-1.5/+-1.2 Nm`, `zeta = 0.80`, combined realistic),
     - Control-loop latency sweep (FIFO & Direct ZOH at `0, 10, 20, 35, 100 ms`),
     - 5-tier OOD dynamic stress (`55001..55500`),
     - Dense clutter scaling (`K in {2, 4, 6, 8, 10}`, single-shot + Retry-Only).
3. **Compact Partial-Observability Boundary Test (`n = 200` or `n = 500` fresh seeds):**
   - Zero-shot intermittent visual frame dropout comparing `V_val`-selected Stage-2 `Static Linear-152`, `Compact MLP`, `Single-tau DNA`, and `Full Dual-Timescale DNA` (plus `Heavy LSTM-128` reference).
   - **Dropout Model:** At 500 Hz, visual channels (object position/velocity/looming/alignment derived from camera) experience random burst packet loss at **20%** and **40%** target dropout rates, holding the last valid visual observation stale across **20–40 ms** burst intervals (`10–20` ticks) while onboard joint proprioception and 6-part tactile channels continue updating at 500 Hz.
   - Report exact accuracy, mechanical energy, and exact paired McNemar `p`-values transparently regardless of outcome.

---

## 4. Statistical Rules (Prespecified Before Execution)
- Paired non-inferiority margin: `Delta = 5.0` percentage points (`alpha = 0.05`, one-sided) via **Tango (1998) paired score test**, with step-down Holm–Bonferroni correction across the 4 primary 0 ms heavy baselines.
- Multi-seed summaries use unbiased sample SD (`N-1` denominator).
- Direct architecture comparisons report exact two-sided paired McNemar `p`-values (with Holm correction where families of tests are run).

---

## 5. Estimated Compute & Wall-Clock Time (Local CPU + RTX 3090)
- **Stage-2 Training (60 runs × 2,280 rollouts):** ~5 min/run single-threaded; with 8-worker Node parallel pool (~16 logical cores available), estimated **~35–45 minutes** wall-clock total.
- **Fresh `n = 500` Evaluation (60 compact models × 2 regimes + heavy baselines on RTX 3090 + stress sweeps + visual dropout test):** estimated **~20–30 minutes** wall-clock total.
- **Total Phase 2 Compute Budget:** ~55–75 minutes wall-clock on local workstation; zero external cloud cost.


---

## Amendment (Post-5-Seed Extension & Controlled Teacher Comparison)

> **Audit Transparency Record (appended without altering the original 5-seed protocol above):**

The original 5-seed matched Stage-2 evaluations (`seeds = {101, 202, 303, 404, 505}`) on $\mathcal{T}_{500}$ (`70001..70500` and `80001..80500`), together with the Dual-$\tau$-taught large baseline evaluations (`eval_heavy500_*.json`), 5-seed robustness stress sweeps (`eval_stress_*.json`), and initial dropout sweep (`eval_partial_obs_dropout.json`), were completed on **2026-12-25** (`eval500_*` shards: `2026-12-25T03:51:18Z`–`2026-12-25T04:26:09Z`; `eval_heavy500_baseball.json`: `2026-12-25T04:26:23Z`; `eval_heavy500_bin_sorting.json`: `2026-12-25T06:04:06Z`).

After inspecting the 5-seed results, the following additions were executed on **2026-12-26** using the identical 5,520-rollout Stage-1+Stage-2 training budget, validation-only selection rule ($\mathcal{V}_{\text{val}}$), and held-out test partitions ($\mathcal{T}_{500}$, OOD `55001..55500`, clutter `65001..65100`):

1. **10-Seed Extension (`seeds = {606, 707, 808, 909, 1010}`):** Five additional random seeds per architecture per task (+60 Stage-1 + 60 Stage-2 runs; `eval500_*` shards `2026-12-26T07:23:27Z`–`2026-12-26T07:47:55Z`; 10-seed stress/dropout refresh `2026-12-26T07:50:35Z`). Each architecture's 10-seed representative was re-selected solely by highest $\mathcal{V}_{\text{val}}$ score across all 10 seeds.
2. **Exact 10-vs-10 Permutation Tests (`phase2_permutation_tests_10seed.json`):** Added across all $\binom{20}{10} = 184{,}756$ partitions for all 60 pairwise comparisons (15 pairs $\times$ 2 tasks $\times$ 2 regimes), reporting both 15-pair family Holm adjustment ($p = 0.0141$) and global 60-test Holm adjustment ($p = 0.0565$).
3. **Single-$\tau$-Taught Large Baseline Comparison (`task8_single_tau_demo_meta.json`: `2026-12-26T07:50:31Z`; `task8_single_tau_heavy_eval.json`: `2026-12-26T08:06:24Z`):** Added controlled behavioural-cloning retraining of the identical four large architectures (`MLP-256`, `LSTM-128`, `ACT`, `Diffusion`) on successful demonstrations from the 10-seed $\mathcal{V}_{\text{val}}$-selected Single-$\tau$ controllers (`s606` Task 1, `s202` Task 2).
4. **Expanded Partial-Observability & ARM ELF Audits (`task8_dropout_nol2_and_linear_diag.json`: `2026-12-26T06:09:16Z`; `task8_arm_elf_all_compact.json`):** Added `Dual-tau without L2` and `CTRNN` to the 500-seed visual dropout suite, per-step trajectory logging on `Linear-152`, and linked Cortex-M4F/M7 ELF size builds across all five policy families.

**Prespecification Scope:** Only the $\Delta = 5.0$~pp one-sided Tango paired score non-inferiority margin and the Dual-$\tau$-teacher comparison were prespecified prior to inspecting $\mathcal{T}_{500}$. The 10-seed extension, the exact permutation tests, and the Single-$\tau$-teacher comparisons were added later and are explicitly reported as not prespecified in the manuscript.

**Reason for extension:** Following the initial five-seed evaluation, we observed substantial between-seed variance (leaving 5-vs-5 comparisons underpowered) and suspected that large imitation-baseline performance was constrained by the weaker Dual-tau seed 101 teacher. We therefore added five training seeds (606--1010) under the identical rollout budget, validation rule, and held-out test suites, introduced exact 10-vs-10 permutation tests, and trained a matched Single-tau-teacher large-baseline suite to quantify teacher-quality effects.
