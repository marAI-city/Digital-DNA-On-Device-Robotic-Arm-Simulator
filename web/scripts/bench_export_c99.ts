/**
 * JCDE Digital DNA Benchmark Suite — Export ISO C99 W8A32/FP32 Header + Real 500 Hz Traces for All 3 V_val-Selected Genes
 *   1. DNA_BASEBALL_R1 (from benchmark_suite/dna_baseball_final_val_selected.json)
 *   2. DNA_BIN_SORTING_R1 (from benchmark_suite/dna_bin_sorting_final_val_selected.json)
 *   3. DNA_CLEAR_RED_BINC_R1 (from benchmark_suite/dna_clear_red_binC_final_val_selected.json)
 * Also exports real 600-step 500 Hz MuJoCo trajectories (obs + FP64 readout + W8A32 readout)
 * on validation seeds (41001, 42001, 43001) for host C99 verification without touching test seeds.
 */
import fs from 'node:fs';
import path from 'node:path';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { buildScenarioMjcf } from '../src/physics/mjcfBuilder';
import { BaseballCatchScenario } from '../src/scenarios/baseballCatch';
import { BinPickAndPlaceScenario } from '../src/scenarios/binPickAndPlace';
import {
  encodeBaseballSpatioPhysicalObs, decodeBaseballMotorReadout,
  encodeBinSortingObs, decodeBinSortingMotorReadout, setPerceptionNoiseSeed
} from '../src/models/digitalDnaAgent';
import { DEFAULT_DISTURBANCE } from '../src/scenarios/baseScenario';
import { SeededRNG } from '../src/utils/prng';
import type { AgentObservation, DigitalDnaGenome } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const REV_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'benchmark_suite');
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

function quantizeI8(arr: number[]) {
  let maxAbs = 1e-8;
  for (const v of arr) if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  const scale = Math.fround(maxAbs / 127.0);
  const q: number[] = [];
  let maxErr = 0;
  for (const v of arr) {
    const qi = clamp(Math.round(v / scale), -127, 127);
    q.push(qi);
    const err = Math.abs(Math.fround(qi * scale) - v);
    if (err > maxErr) maxErr = err;
  }
  return { q, scale, maxAbs, maxErr };
}

function fmtF32(arr: number[]): string {
  return arr.map((v) => `${Number(v).toFixed(7)}f`).join(', ');
}
function fmtI8(arr: number[]): string {
  return arr.join(', ');
}

function emitGeneBlock(sym: string, g: DigitalDnaGenome) {
  const w = g.weights;
  const qp = quantizeI8(w.W_phys);
  const qm = quantizeI8(w.W_mem);
  const qe = quantizeI8(w.W_elig);
  const qo = quantizeI8(w.W_out);
  const maxW = Math.max(qp.maxAbs, qm.maxAbs, qe.maxAbs, qo.maxAbs);
  const maxErr = Math.max(qp.maxErr, qm.maxErr, qe.maxErr, qo.maxErr);

  const code = `
/* Gene: ${g.genomeId} (max|W|=${maxW.toFixed(4)}, maxWeightQuantErr=${maxErr.toFixed(5)}) */
static const DigitalDnaGenomeF32 ${sym}_F32 = {
  { ${fmtF32(w.W_phys)} },
  { ${fmtF32(w.W_mem)} },
  { ${fmtF32(w.b_soma)} },
  { ${fmtF32(w.tau_m)} },
  { ${fmtF32(w.W_elig)} },
  { ${fmtF32(w.alpha_mem)} },
  { ${fmtF32(w.beta_mem)} },
  { ${fmtF32(w.W_out)} },
  { ${fmtF32(w.b_out)} }
};

static const DigitalDnaGenomeI8 ${sym}_I8 = {
  { ${fmtI8(qp.q)} },
  { ${fmtI8(qm.q)} },
  { ${fmtI8(qe.q)} },
  { ${fmtI8(qo.q)} },
  ${qp.scale.toFixed(8)}f, ${qm.scale.toFixed(8)}f, ${qe.scale.toFixed(8)}f, ${qo.scale.toFixed(8)}f,
  { ${fmtF32(w.b_soma)} },
  { ${fmtF32(w.tau_m)} },
  { ${fmtF32(w.alpha_mem)} },
  { ${fmtF32(w.beta_mem)} },
  { ${fmtF32(w.b_out)} }
};
`;
  return { code, maxW: Number(maxW.toFixed(4)), maxErr: Number(maxErr.toFixed(5)) };
}

class DnaF64 {
  v = new Float64Array(16); h = new Float64Array(8); out = new Float32Array(8);
  readonly cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  constructor(public g: DigitalDnaGenome) {}
  reset() { this.v.fill(0); this.h.fill(0); }
  step(obs: Float32Array, dt: number): Float32Array {
    const w = this.g.weights;
    for (let i = 0; i < 16; i++) {
      let pre = w.b_soma[i];
      for (let j = 0; j < 18; j++) pre += w.W_phys[i * 18 + j] * obs[j];
      for (let k = 0; k < 8; k++) pre += w.W_mem[i * 8 + k] * this.h[k];
      this.v[i] += (dt / Math.max(dt, w.tau_m[i])) * (-this.v[i] + Math.tanh(pre));
    }
    for (let k = 0; k < 8; k++) {
      let proj = this.cues[k];
      for (let i = 0; i < 16; i++) proj += w.W_elig[k * 16 + i] * this.v[i];
      this.h[k] = clamp(this.h[k] + dt * (-w.alpha_mem[k] * this.h[k] + w.beta_mem[k] * Math.tanh(proj)), -3, 3);
    }
    for (let o = 0; o < 8; o++) {
      let s = w.b_out[o];
      for (let i = 0; i < 16; i++) s += w.W_out[o * 16 + i] * this.v[i];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

async function main() {
  const gT1: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(REV_DIR, 'dna_baseball_final_val_selected.json'), 'utf-8'));
  const gT2: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(REV_DIR, 'dna_bin_sorting_final_val_selected.json'), 'utf-8'));
  const gClear: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(REV_DIR, 'dna_clear_red_binC_final_val_selected.json'), 'utf-8'));

  const b1 = emitGeneBlock('DNA_BASEBALL_R1', gT1);
  const b2 = emitGeneBlock('DNA_BIN_SORTING_R1', gT2);
  const b3 = emitGeneBlock('DNA_CLEAR_RED_BINC_R1', gClear);

  const header = `/*
 * Digital DNA Digital DNA Benchmark Suite — Zero-Dependency ISO C99 Firmware Header
 * All 3 genes strictly selected on disjoint validation suites (V_val), 0% test-set leakage.
 * Each gene: 728 active parameters (672 INT8 weights + 4 scales + 56 FP32 vectors = 912 B W8A32 / 2,912 B FP32).
 */
#ifndef DIGITAL_DNA_MCU_R1_H
#define DIGITAL_DNA_MCU_R1_H

#include <stdint.h>
#include <math.h>

#define DNA_IN_DIM   18
#define DNA_N_SOMA   16
#define DNA_N_MEM    8
#define DNA_OUT_DIM  8

typedef struct {
  float v[DNA_N_SOMA];
  float h[DNA_N_MEM];
} DigitalDnaState;

typedef struct {
  float W_phys[DNA_N_SOMA * DNA_IN_DIM];
  float W_mem[DNA_N_SOMA * DNA_N_MEM];
  float b_soma[DNA_N_SOMA];
  float tau_m[DNA_N_SOMA];
  float W_elig[DNA_N_MEM * DNA_N_SOMA];
  float alpha_mem[DNA_N_MEM];
  float beta_mem[DNA_N_MEM];
  float W_out[DNA_OUT_DIM * DNA_N_SOMA];
  float b_out[DNA_OUT_DIM];
} DigitalDnaGenomeF32;

typedef struct {
  int8_t W_phys_q[DNA_N_SOMA * DNA_IN_DIM];
  int8_t W_mem_q[DNA_N_SOMA * DNA_N_MEM];
  int8_t W_elig_q[DNA_N_MEM * DNA_N_SOMA];
  int8_t W_out_q[DNA_OUT_DIM * DNA_N_SOMA];
  float s_phys, s_mem, s_elig, s_out;
  float b_soma[DNA_N_SOMA];
  float tau_m[DNA_N_SOMA];
  float alpha_mem[DNA_N_MEM];
  float beta_mem[DNA_N_MEM];
  float b_out[DNA_OUT_DIM];
} DigitalDnaGenomeI8;

static const float DNA_STATIC_CUES[DNA_N_MEM] = { 0.0f, 0.0f, 0.42f, 0.50f, 0.03f, 0.0f, 0.0f, 0.0f };

static inline void digital_dna_reset(DigitalDnaState *st) {
  for (int i = 0; i < DNA_N_SOMA; ++i) st->v[i] = 0.0f;
  for (int k = 0; k < DNA_N_MEM; ++k)  st->h[k] = 0.0f;
}

static inline void digital_dna_step_f32(
    DigitalDnaState *st, const DigitalDnaGenomeF32 *g,
    const float obs[DNA_IN_DIM], float dt, float out[DNA_OUT_DIM]) {
  for (int i = 0; i < DNA_N_SOMA; ++i) {
    float pre = g->b_soma[i];
    const int rp = i * DNA_IN_DIM;
    for (int j = 0; j < DNA_IN_DIM; ++j) pre += g->W_phys[rp + j] * obs[j];
    const int rm = i * DNA_N_MEM;
    for (int k = 0; k < DNA_N_MEM; ++k) pre += g->W_mem[rm + k] * st->h[k];
    const float tau = g->tau_m[i] > dt ? g->tau_m[i] : dt;
    st->v[i] += (dt / tau) * (-st->v[i] + tanhf(pre));
  }
  for (int k = 0; k < DNA_N_MEM; ++k) {
    float proj = DNA_STATIC_CUES[k];
    const int re = k * DNA_N_SOMA;
    for (int i = 0; i < DNA_N_SOMA; ++i) proj += g->W_elig[re + i] * st->v[i];
    float hn = st->h[k] + dt * (-g->alpha_mem[k] * st->h[k] + g->beta_mem[k] * tanhf(proj));
    if (hn > 3.0f) hn = 3.0f; else if (hn < -3.0f) hn = -3.0f;
    st->h[k] = hn;
  }
  for (int o = 0; o < DNA_OUT_DIM; ++o) {
    float s = g->b_out[o];
    const int ro = o * DNA_N_SOMA;
    for (int i = 0; i < DNA_N_SOMA; ++i) s += g->W_out[ro + i] * st->v[i];
    out[o] = tanhf(s);
  }
}

static inline void digital_dna_step_i8(
    DigitalDnaState *st, const DigitalDnaGenomeI8 *g,
    const float obs[DNA_IN_DIM], float dt, float out[DNA_OUT_DIM]) {
  for (int i = 0; i < DNA_N_SOMA; ++i) {
    float ap = 0.0f, am = 0.0f;
    const int rp = i * DNA_IN_DIM;
    for (int j = 0; j < DNA_IN_DIM; ++j) ap += (float)g->W_phys_q[rp + j] * obs[j];
    const int rm = i * DNA_N_MEM;
    for (int k = 0; k < DNA_N_MEM; ++k) am += (float)g->W_mem_q[rm + k] * st->h[k];
    const float pre = g->b_soma[i] + g->s_phys * ap + g->s_mem * am;
    const float tau = g->tau_m[i] > dt ? g->tau_m[i] : dt;
    st->v[i] += (dt / tau) * (-st->v[i] + tanhf(pre));
  }
  for (int k = 0; k < DNA_N_MEM; ++k) {
    float ae = 0.0f;
    const int re = k * DNA_N_SOMA;
    for (int i = 0; i < DNA_N_SOMA; ++i) ae += (float)g->W_elig_q[re + i] * st->v[i];
    const float proj = DNA_STATIC_CUES[k] + g->s_elig * ae;
    float hn = st->h[k] + dt * (-g->alpha_mem[k] * st->h[k] + g->beta_mem[k] * tanhf(proj));
    if (hn > 3.0f) hn = 3.0f; else if (hn < -3.0f) hn = -3.0f;
    st->h[k] = hn;
  }
  for (int o = 0; o < DNA_OUT_DIM; ++o) {
    float ao = 0.0f;
    const int ro = o * DNA_N_SOMA;
    for (int i = 0; i < DNA_N_SOMA; ++i) ao += (float)g->W_out_q[ro + i] * st->v[i];
    out[o] = tanhf(g->b_out[o] + g->s_out * ao);
  }
}
${b1.code}
${b2.code}
${b3.code}
#endif /* DIGITAL_DNA_MCU_R1_H */
`;

  fs.writeFileSync(path.join(REV_DIR, 'digital_dna_mcu_final.h'), header, 'utf-8');

  // Collect real 600-step 500 Hz MuJoCo trajectories for all 3 genes on V_val seeds
  const engine = new MujocoEngine();
  await engine.init();
  const bSc = new BaseballCatchScenario();
  const binSc = new BinPickAndPlaceScenario();

  const collectTrace = (kind: 'baseball' | 'bin_sorting' | 'clear_red', g: DigitalDnaGenome, seed: number) => {
    const core = new DnaF64(g);
    core.reset();
    const obsList: number[][] = [];
    const outList: number[][] = [];
    const obsB = new Float32Array(18), tB = new Float64Array(6);
    setPerceptionNoiseSeed(seed * 31 + 7);
    if (kind === 'baseball') {
      const rng = new SeededRNG(seed * 193 + 11);
      const spin = Number(rng.range(-1.0, 1.1).toFixed(3));
      const spinEst = spin * 0.95;
      bSc.reset(engine, seed, { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 }, 2);
      for (let s = 0; s < 600; s++) {
        const obs = bSc.getObservation(engine);
        const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsB);
        const o = core.step(obsB, engine.dt);
        obsList.push(Array.from(obsB));
        outList.push(Array.from(o));
        const act = decodeBaseballMotorReadout(obs, o, GAINS, spinEst, tB, { projY: enc.projY, projZ: enc.projZ });
        bSc.beforeStep(engine, act); engine.step(); bSc.afterStep(engine, act);
        if (bSc.isDone(engine)) break;
      }
    } else if (kind === 'bin_sorting') {
      binSc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' });
      binSc.reset(engine, seed, { ...DEFAULT_DISTURBANCE }, 1);
      for (let s = 0; s < 600; s++) {
        const obs = binSc.getObservation(engine);
        const enc = encodeBinSortingObs(obs, obsB);
        const o = core.step(obsB, engine.dt);
        obsList.push(Array.from(obsB));
        outList.push(Array.from(o));
        const act = decodeBinSortingMotorReadout(obs, o, GAINS, tB, enc);
        binSc.beforeStep(engine, act); engine.step(); binSc.afterStep(engine, act);
        if (binSc.isDone(engine)) break;
      }
    } else {
      const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: 4, includeAuxBinC: true });
      engine.loadXml(xml, 'r1_trace_clear.xml');
      engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0, 0]);
      engine.setHandQpos([-0.30, -0.44, -0.14, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06]);
      const blueAdr = engine.getJointQposAdr('blue_ball_free');
      const redAdrs = [1, 2, 3, 4].map((i) => engine.getJointQposAdr(`red_ball_${i}_free`));
      const redDofs = [1, 2, 3, 4].map((i) => engine.getJointDofAdr(`red_ball_${i}_free`));
      const rng = new SeededRNG(seed * 733 + 19);
      const pts: [number, number][] = [[BIN_A[0] + rng.range(-0.07, 0.07), BIN_A[1] + rng.range(-0.07, 0.07)]];
      for (let i = 0; i < 4; i++) {
        let pl: [number, number] | null = null;
        for (let a = 0; a < 200; a++) {
          const rx = BIN_A[0] + rng.range(-0.10, 0.10), ry = BIN_A[1] + rng.range(-0.10, 0.10);
          if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= 0.088)) { pl = [rx, ry]; break; }
        }
        pts.push(pl ?? [BIN_A[0] + rng.range(-0.10, 0.10), BIN_A[1] + rng.range(-0.10, 0.10)]);
      }
      const d = engine.data!;
      const setB = (a: number, x: number, y: number) => {
        d.qpos[a] = x; d.qpos[a + 1] = y; d.qpos[a + 2] = BIN_A[2] + 0.044;
        d.qpos[a + 3] = 1; d.qpos[a + 4] = 0; d.qpos[a + 5] = 0; d.qpos[a + 6] = 0;
      };
      setB(blueAdr, pts[0][0], pts[0][1]);
      for (let i = 0; i < 4; i++) setB(redAdrs[i], pts[i + 1][0], pts[i + 1][1]);
      engine.forward(); engine.resetMetrics();
      const tAdr = redAdrs[0], tDof = redDofs[0];
      engine.includeRedTactile = true;
      engine.targetTactileGeomId = engine.getGeomId('red_ball_1_geom');
      for (let s = 0; s < 600; s++) {
        const { q, qd, qfrcBias } = engine.getArmState(), { handQ, handQd, handQfrcBias } = engine.getHandState();
        const eePos = engine.getEndEffectorPos(), eeMat = engine.getEndEffectorMat(), { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
        const hc = engine.metrics.handContact;
        const obs: AgentObservation = {
          scenario: 'bin_sorting', simTime: engine.metrics.simTime, dt: engine.dt,
          q, qd, qfrcBias, handQ, handQd, handQfrcBias, eePos, eeVel, eeMat, jacP, jacR,
          objectPos: [d.qpos[tAdr], d.qpos[tAdr + 1], d.qpos[tAdr + 2]],
          objectVel: [d.qvel[tDof], d.qvel[tDof + 1], d.qvel[tDof + 2]],
          targetPos: [BIN_C[0], BIN_C[1], BIN_C[2] + 0.12],
          sloshAngles: [0, 0], sloshAngVels: [0, 0], impactForceN: hc.totalHandForceN, phase: 0,
          extra: { redX: d.qpos[blueAdr], redY: d.qpos[blueAdr + 1], redZ: d.qpos[blueAdr + 2], handContactN: hc.totalHandForceN, fingerPartsTouching: hc.activePartsCount }
        };
        const enc = encodeBinSortingObs(obs, obsB);
        const o = core.step(obsB, engine.dt);
        obsList.push(Array.from(obsB));
        outList.push(Array.from(o));
        const act = decodeBinSortingMotorReadout(obs, o, GAINS, tB, enc);
        engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
      }
      engine.includeRedTactile = false; engine.targetTactileGeomId = -1;
    }
    return { seed, steps: obsList.length, obs: obsList, out: outList };
  };

  const traces = {
    baseball: { ...collectTrace('baseball', gT1, 41001), maxW: b1.maxW, maxWeightQuantErr: b1.maxErr },
    bin_sorting: { ...collectTrace('bin_sorting', gT2, 42001), maxW: b2.maxW, maxWeightQuantErr: b2.maxErr },
    clear_red: { ...collectTrace('clear_red', gClear, 43001), maxW: b3.maxW, maxWeightQuantErr: b3.maxErr }
  };
  fs.writeFileSync(path.join(REV_DIR, 'c99_final_traces.json'), JSON.stringify(traces));
  console.log('[EXPORTED benchmark_suite/digital_dna_mcu_final.h & c99_final_traces.json]', {
    baseball: { steps: traces.baseball.steps, maxW: b1.maxW, maxErr: b1.maxErr },
    bin_sorting: { steps: traces.bin_sorting.steps, maxW: b2.maxW, maxErr: b2.maxErr },
    clear_red: { steps: traces.clear_red.steps, maxW: b3.maxW, maxErr: b3.maxErr }
  });
  process.exit(0);
}

main().catch((e) => { console.error(e); process.exit(1); });
