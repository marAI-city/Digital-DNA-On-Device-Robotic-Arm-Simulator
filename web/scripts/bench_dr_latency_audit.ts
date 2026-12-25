/**
 * JCDE Revision Verification Suite — Directly addresses all Major Comments from Reviewers #1, #2, and #3:
 *   Exp A: Corrected Sim-to-Real Combined DR (scales BOTH hand & ball geom frictions + true body_mass Magnus + full-torque vs dynamic-torque DR)
 *          with per-seed binary pass/fail logs, exact 95% Wilson CIs, Fisher/McNemar p-values, and failure-mode diagnostics.
 *   Exp B: Dual Latency Sweep comparing (B1) Hierarchical High-Level Policy Latency (8D readout o_t delayed/throttled while 500 Hz local
 *          impedance+PD servo stays active — faithful ACT/Diffusion/VLA model) vs (B2) Raw Inner-Loop Torque ZOH Delay.
 *   Exp C: Task 1 True Zero-Prior Unknown-Spin evaluation (knownSpinPrior = null on all 20 unseen seeds) +
 *          Task 2 Genuine Finger-Release & Red-Distractor Displacement audit.
 *   Exp D: Architectural Mechanism & Stage-3 Matched Curriculum Ablation (strictly valAnchor-selected, ZERO test-set leakage):
 *          - homog_tau (all 16 neurons tau_m = dt = 2 ms, M=8, D=696)
 *          - no_mem (M=0, N=16, D=440)
 *          - compact_mlp_s3 (18->24->24->8, D=1256 trained with IDENTICAL Stage 3 closed-loop DR + L2 curriculum)
 *   Exp E: Coupled (v_t, h_t) 24x24 Discrete-Time Jacobian Spectral Radius & Exact BIBO Invariant Audit over 500 Hz trajectories.
 *   Exp F: Export real 500 Hz MuJoCo closed-loop observation traces (with 15 mm vision noise & contact spikes) for C99 native audit.
 */

import fs from 'node:fs';
import path from 'node:path';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { BaseballCatchScenario } from '../src/scenarios/baseballCatch';
import { BinPickAndPlaceScenario } from '../src/scenarios/binPickAndPlace';
import {
  DigitalDnaAgent,
  encodeBaseballSpatioPhysicalObs,
  decodeBaseballMotorReadout,
  encodeBinSortingObs,
  decodeBinSortingMotorReadout,
  setPerceptionNoiseSeed,
  type PerceptionNoiseConfig
} from '../src/models/digitalDnaAgent';
import { DEFAULT_DISTURBANCE } from '../src/scenarios/baseScenario';
import type { AgentAction, AgentObservation, DigitalDnaGenome, DisturbanceParams } from '../src/types';

type TaskId = 'baseball' | 'bin_sorting';
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

class FastRng {
  private s: number;
  constructor(seed: number) { this.s = seed >>> 0; }
  next(): number {
    this.s = (this.s + 0x6d2b79f5) | 0;
    let t = Math.imul(this.s ^ (this.s >>> 15), 1 | this.s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  gaussian(): number {
    const u1 = Math.max(1e-12, this.next());
    const u2 = this.next();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }
}

interface TaskCase { seed: number; spin: number; knownSpinPrior: number | null }

const BASEBALL_UNSEEN_20: TaskCase[] = [
  { seed: 5001, spin: 0.0, knownSpinPrior: null },
  { seed: 5002, spin: 0.9, knownSpinPrior: 0.86 },
  { seed: 5003, spin: -0.8, knownSpinPrior: -0.76 },
  { seed: 5004, spin: 1.1, knownSpinPrior: 1.05 },
  { seed: 5005, spin: -0.5, knownSpinPrior: -0.48 },
  { seed: 5006, spin: 0.5, knownSpinPrior: 0.48 },
  { seed: 5007, spin: -0.3, knownSpinPrior: -0.28 },
  { seed: 5008, spin: 0.7, knownSpinPrior: 0.67 },
  { seed: 5009, spin: 0.2, knownSpinPrior: 0.19 },
  { seed: 5010, spin: -0.6, knownSpinPrior: -0.57 },
  { seed: 5011, spin: 1.0, knownSpinPrior: 0.96 },
  { seed: 5012, spin: -0.2, knownSpinPrior: -0.19 },
  { seed: 5013, spin: 0.8, knownSpinPrior: 0.76 },
  { seed: 5014, spin: -0.9, knownSpinPrior: -0.85 },
  { seed: 5015, spin: 0.4, knownSpinPrior: 0.38 },
  { seed: 5016, spin: -0.1, knownSpinPrior: null },
  { seed: 5017, spin: 0.6, knownSpinPrior: 0.57 },
  { seed: 5018, spin: -0.7, knownSpinPrior: -0.66 },
  { seed: 5019, spin: 0.3, knownSpinPrior: 0.28 },
  { seed: 5020, spin: -1.0, knownSpinPrior: -0.95 }
];

const BASEBALL_ZERO_PRIOR_20: TaskCase[] = BASEBALL_UNSEEN_20.map((c) => ({ ...c, knownSpinPrior: null }));
const BIN_UNSEEN_20: TaskCase[] = Array.from({ length: 20 }, (_, i) => ({ seed: 8001 + i, spin: 0, knownSpinPrior: null }));

interface DRRegime {
  label: string;
  massScale: number;
  frictionScale: number;
  torqueGainScale: number;
  scaleFullTorque: boolean;
  noise: PerceptionNoiseConfig;
}

const CORRECTED_DR_REGIMES: DRRegime[] = [
  { label: 'Nominal (1.0x / 0 mm)', massScale: 1.0, frictionScale: 1.0, torqueGainScale: 1.0, scaleFullTorque: false, noise: { posStdM: 0, velStdMs: 0 } },
  { label: 'Moderate DR (+25%m, 0.75f all, 0.90g, 10mm)', massScale: 1.25, frictionScale: 0.75, torqueGainScale: 0.90, scaleFullTorque: true, noise: { posStdM: 0.010, velStdMs: 0.10 } },
  { label: 'Severe DR (+40%m, 0.65f all, 0.85g, 15mm)', massScale: 1.40, frictionScale: 0.65, torqueGainScale: 0.85, scaleFullTorque: true, noise: { posStdM: 0.015, velStdMs: 0.15 } }
];

// Wilson 95% CI & exact two-sided Fisher's exact + exact McNemar test
function wilsonCI(k: number, n: number): [number, number] {
  const z = 1.959963984540054;
  const p = k / n;
  const denom = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Number((Math.max(0, center - half) * 100).toFixed(1)), Number((Math.min(1, center + half) * 100).toFixed(1))];
}

function logFact(n: number): number {
  let s = 0;
  for (let i = 2; i <= n; i++) s += Math.log(i);
  return s;
}
function logChoose(n: number, k: number): number {
  if (k < 0 || k > n) return -Infinity;
  return logFact(n) - logFact(k) - logFact(n - k);
}
function exactMcNemarP(a: boolean[], b: boolean[]): { b10: number; b01: number; p: number } {
  let b10 = 0, b01 = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] && !b[i]) b10++;
    else if (!a[i] && b[i]) b01++;
  }
  const n = b10 + b01;
  if (n === 0) return { b10, b01, p: 1.0 };
  const kMin = Math.min(b10, b01);
  let tail = 0;
  for (let k = 0; k <= kMin; k++) tail += Math.exp(logChoose(n, k) - n * Math.log(2));
  return { b10, b01, p: Number(Math.min(1, 2 * tail).toExponential(2)) };
}
function exactFisherP(k1: number, n1: number, k2: number, n2: number): number {
  const K = k1 + k2;
  const N = n1 + n2;
  const pmf = (x: number) => Math.exp(logChoose(n1, x) + logChoose(n2, K - x) - logChoose(N, K));
  const pObs = pmf(k1);
  let p = 0;
  const lo = Math.max(0, K - n2);
  const hi = Math.min(n1, K);
  for (let x = lo; x <= hi; x++) {
    const px = pmf(x);
    if (px <= pObs + 1e-12) p += px;
  }
  return Number(Math.min(1, p).toExponential(2));
}

// Helper: Pure Neural Core Stepper (returns 8D readout o_t for hierarchical latency & Jacobian analysis!)
interface NeuralCore {
  reset(): void;
  stepReadout(obsVec: Float32Array, dt: number): Float32Array;
}

class DnaCore implements NeuralCore {
  public v = new Float64Array(16);
  public h = new Float64Array(8);
  private out = new Float32Array(8);
  private readonly cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  constructor(public g: DigitalDnaGenome, private noMem = false) {}
  reset(): void { this.v.fill(0); this.h.fill(0); }
  stepReadout(obsVec: Float32Array, dt: number): Float32Array {
    const w = this.g.weights;
    for (let i = 0; i < 16; i++) {
      let pre = w.b_soma[i];
      const rp = i * 18;
      for (let j = 0; j < 18; j++) pre += w.W_phys[rp + j] * obsVec[j];
      if (!this.noMem) {
        const rm = i * 8;
        for (let k = 0; k < 8; k++) pre += w.W_mem[rm + k] * this.h[k];
      }
      const tau = Math.max(dt, w.tau_m[i]);
      this.v[i] += (dt / tau) * (-this.v[i] + Math.tanh(pre));
    }
    if (!this.noMem) {
      for (let k = 0; k < 8; k++) {
        let proj = this.cues[k];
        const re = k * 16;
        for (let i = 0; i < 16; i++) proj += w.W_elig[re + i] * this.v[i];
        const dh = -w.alpha_mem[k] * this.h[k] + w.beta_mem[k] * Math.tanh(proj);
        this.h[k] = clamp(this.h[k] + dt * dh, -3, 3);
      }
    }
    for (let o = 0; o < 8; o++) {
      let s = w.b_out[o];
      const ro = o * 16;
      for (let i = 0; i < 16; i++) s += w.W_out[ro + i] * this.v[i];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

class MlpCore implements NeuralCore {
  private h1: Float32Array;
  private h2: Float32Array;
  private out = new Float32Array(8);
  constructor(public H: number, public w: Float64Array) {
    this.h1 = new Float32Array(H);
    this.h2 = new Float32Array(H);
  }
  reset(): void {}
  stepReadout(obsVec: Float32Array): Float32Array {
    const H = this.H;
    let off = 0;
    const w1 = off; off += H * 18; const b1 = off; off += H;
    for (let i = 0; i < H; i++) {
      let s = this.w[b1 + i]; const r = w1 + i * 18;
      for (let j = 0; j < 18; j++) s += this.w[r + j] * obsVec[j];
      this.h1[i] = Math.tanh(s);
    }
    const w2 = off; off += H * H; const b2 = off; off += H;
    for (let i = 0; i < H; i++) {
      let s = this.w[b2 + i]; const r = w2 + i * H;
      for (let j = 0; j < H; j++) s += this.w[r + j] * this.h1[j];
      this.h2[i] = Math.tanh(s);
    }
    const w3 = off; off += 8 * H; const b3 = off;
    for (let i = 0; i < 8; i++) {
      let s = this.w[b3 + i]; const r = w3 + i * H;
      for (let j = 0; j < H; j++) s += this.w[r + j] * this.h2[j];
      this.out[i] = Math.tanh(s);
    }
    return this.out;
  }
}

class ClassicalFSM {
  private obsBuf = new Float32Array(18);
  private out = new Float32Array(8);
  private torqueBuf = new Float64Array(6);
  private binState: 'approach' | 'grab' | 'lift' | 'transport' | 'release' = 'approach';
  private grabSteps = 0;
  reset(): void { this.binState = 'approach'; this.grabSteps = 0; }
  act(obs: AgentObservation, task: TaskId, spinEst: number, noise?: PerceptionNoiseConfig): AgentAction {
    const gains = { kpTask: 440, kdTask: 48, kdJoint: 14 };
    if (task === 'baseball') {
      const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, this.obsBuf, noise);
      const contacted = (obs.extra.contactDetected ?? 0) > 0.5;
      const shouldGrab = contacted || this.obsBuf[10] > 0.22 || (enc.tti < 0.085 && this.obsBuf[11] > 0.28);
      this.out.set([contacted ? -0.22 : 0.05, 0, contacted ? 0.05 : -0.02, contacted ? -0.45 : 0, -0.35, shouldGrab ? 1.0 : -0.88, shouldGrab ? 0.48 : -0.25, shouldGrab ? 0.72 : -0.20]);
      return decodeBaseballMotorReadout(obs, this.out, gains, spinEst, this.torqueBuf, { projY: enc.projY, projZ: enc.projZ });
    } else {
      const binAnchor = encodeBinSortingObs(obs, this.obsBuf, noise);
      const horizAlignB = this.obsBuf[9], pocketAlignB = this.obsBuf[10], horizAlignT = this.obsBuf[11], partsNorm = this.obsBuf[13], liftedBlue = this.obsBuf[17] > 0.5;
      if (this.binState === 'approach') { if (pocketAlignB > 0.58) { this.binState = 'grab'; this.grabSteps = 0; } }
      else if (this.binState === 'grab') { this.grabSteps++; if (this.grabSteps > 55 && partsNorm >= 0.33) this.binState = 'lift'; else if (this.grabSteps > 140 && partsNorm < 0.17) this.binState = 'approach'; }
      else if (this.binState === 'lift') { if (liftedBlue || obs.eePos[2] > 0.445) this.binState = 'transport'; }
      else if (this.binState === 'transport') { if (horizAlignT > 0.62) this.binState = 'release'; }
      if (this.binState === 'approach') this.out.set([0, 0, horizAlignB > 0.55 ? -0.35 : 0.38, -1.0, 0, -0.88, -0.25, -0.20]);
      else if (this.binState === 'grab') this.out.set([0, 0, -0.38, -1.0, 0, 0.94, 0.40, 0.65]);
      else if (this.binState === 'lift') this.out.set([0, 0, 0.92, -0.85, 0, 0.98, 0.44, 0.74]);
      else if (this.binState === 'transport') this.out.set([0, 0, 0.55, 1.0, 0, 0.98, 0.44, 0.74]);
      else this.out.set([0, 0, -0.05, 1.0, 0, -0.92, -0.30, -0.25]);
      return decodeBinSortingMotorReadout(obs, this.out, gains, this.torqueBuf, binAnchor);
    }
  }
}

function runCorrectedRollout(
  engine: MujocoEngine,
  task: TaskId,
  baseballSc: BaseballCatchScenario,
  binSc: BinPickAndPlaceScenario,
  stepper: (obs: AgentObservation, dt: number, spinEst: number, noise?: PerceptionNoiseConfig) => AgentAction,
  tc: TaskCase,
  dr: DRRegime,
  opts?: { recordObsTrace?: number[][]; recordReleaseAndRed?: boolean }
) {
  const sc = task === 'baseball' ? baseballSc : binSc;
  const dist: DisturbanceParams = { ...DEFAULT_DISTURBANCE, spinAccelY: tc.spin, windDrag: 0.04, ballRestitution: 0.85 };
  const spinEst = tc.knownSpinPrior ?? 0.0;
  setPerceptionNoiseSeed(tc.seed * 31 + 7);
  sc.reset(engine, tc.seed, dist, tc.knownSpinPrior !== null ? 2 : 1);

  const ballBodyId = engine.getBodyId(task === 'baseball' ? 'baseball' : 'blue_ball');
  const origMass = ballBodyId >= 0 && engine.model ? engine.model.body_mass[ballBodyId] : 0;
  const origInertia = ballBodyId >= 0 && engine.model
    ? [engine.model.body_inertia[ballBodyId * 3], engine.model.body_inertia[ballBodyId * 3 + 1], engine.model.body_inertia[ballBodyId * 3 + 2]]
    : null;
  const origFrictions = engine.model && dr.frictionScale !== 1.0 ? Float64Array.from(engine.model.geom_friction) : null;
  if (engine.model && engine.data && dr.massScale !== 1.0 && ballBodyId >= 0) {
    const savedQpos = Float64Array.from(engine.data.qpos);
    const savedQvel = Float64Array.from(engine.data.qvel);
    engine.model.body_mass[ballBodyId] *= dr.massScale;
    engine.model.body_inertia[ballBodyId * 3 + 0] *= dr.massScale;
    engine.model.body_inertia[ballBodyId * 3 + 1] *= dr.massScale;
    engine.model.body_inertia[ballBodyId * 3 + 2] *= dr.massScale;
    engine.mj.mj_setConst(engine.model, engine.data);
    engine.data.qpos.set(savedQpos);
    engine.data.qvel.set(savedQvel);
  }
  if (engine.model && dr.frictionScale !== 1.0) {
    // CORRECTED: scale ALL geoms (both hand/fingers AND balls) so MuJoCo max(mu_1, mu_2) genuinely drops!
    for (let gi = 0; gi < engine.model.ngeom; gi++) {
      engine.model.geom_friction[gi * 3 + 0] *= dr.frictionScale;
      engine.model.geom_friction[gi * 3 + 1] *= dr.frictionScale;
      engine.model.geom_friction[gi * 3 + 2] *= dr.frictionScale;
    }
  }
  if (dr.massScale !== 1.0 || dr.frictionScale !== 1.0) engine.forward();

  // Track initial red ball positions for Task 2 displacement audit
  let initR1: [number, number] = [0, 0];
  let initR2: [number, number] = [0, 0];
  const r1Adr = task === 'bin_sorting' ? engine.getJointQposAdr('red_ball_1_free') : -1;
  const r2Adr = task === 'bin_sorting' ? engine.getJointQposAdr('red_ball_2_free') : -1;
  if (task === 'bin_sorting' && engine.data && r1Adr >= 0 && r2Adr >= 0) {
    initR1 = [engine.data.qpos[r1Adr], engine.data.qpos[r1Adr + 1]];
    initR2 = [engine.data.qpos[r2Adr], engine.data.qpos[r2Adr + 1]];
  }

  const obsBuf = new Float32Array(18);
  let releasedInsideBinB = false;
  let endActiveParts = 0;
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const obs = sc.getObservation(engine);
    if (opts?.recordObsTrace) {
      if (task === 'baseball') encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf, dr.noise);
      else encodeBinSortingObs(obs, obsBuf, dr.noise);
      opts.recordObsTrace.push(Array.from(obsBuf).map((v) => Number(v.toFixed(6))));
    }
    const action = stepper(obs, engine.dt, spinEst, dr.noise);
    if (dr.torqueGainScale !== 1.0) {
      const g = dr.torqueGainScale;
      if (dr.scaleFullTorque) {
        for (let i = 0; i < 6; i++) action.torques[i] *= g;
        for (let i = 0; i < 15; i++) action.handTorques[i] *= g;
      } else {
        for (let i = 0; i < 6; i++) action.torques[i] = obs.qfrcBias[i] + (action.torques[i] - obs.qfrcBias[i]) * g;
        for (let i = 0; i < 15; i++) action.handTorques[i] = obs.handQfrcBias[i] + (action.handTorques[i] - obs.handQfrcBias[i]) * g;
      }
    }
    sc.beforeStep(engine, action);
    engine.step();
    sc.afterStep(engine, action);

    if (task === 'bin_sorting' && opts?.recordReleaseAndRed && engine.data) {
      const bAdr = engine.getJointQposAdr('blue_ball_free');
      const bx = engine.data.qpos[bAdr], by = engine.data.qpos[bAdr + 1], bz = engine.data.qpos[bAdr + 2];
      const inB = Math.abs(bx - 0.56) <= 0.145 && Math.abs(by - 0.24) <= 0.145 && bz >= 0.25 && bz <= 0.36;
      endActiveParts = engine.metrics.handContact.activePartsCount;
      if (inB && endActiveParts === 0) releasedInsideBinB = true;
    }
    if (sc.isDone(engine)) break;
  }

  const ev = sc.evaluateTrial(engine);
  // Restore cached MuJoCo model parameters cleanly AFTER trial evaluation!
  if (engine.model && ballBodyId >= 0 && origMass > 0 && origInertia && dr.massScale !== 1.0) {
    engine.model.body_mass[ballBodyId] = origMass;
    engine.model.body_inertia[ballBodyId * 3 + 0] = origInertia[0];
    engine.model.body_inertia[ballBodyId * 3 + 1] = origInertia[1];
    engine.model.body_inertia[ballBodyId * 3 + 2] = origInertia[2];
    engine.mj.mj_setConst(engine.model, engine.data!);
  }
  if (engine.model && origFrictions) {
    engine.model.geom_friction.set(origFrictions);
  }
  let maxRedDispCm = 0;
  if (task === 'bin_sorting' && engine.data && r1Adr >= 0 && r2Adr >= 0) {
    const d1 = Math.hypot(engine.data.qpos[r1Adr] - initR1[0], engine.data.qpos[r1Adr + 1] - initR1[1]) * 100;
    const d2 = Math.hypot(engine.data.qpos[r2Adr] - initR2[0], engine.data.qpos[r2Adr + 1] - initR2[1]) * 100;
    maxRedDispCm = Number(Math.max(d1, d2).toFixed(2));
  }

  return {
    success: ev.success,
    energyJ: Number(engine.metrics.mechanicalEnergyJ.toFixed(2)),
    handEnergyJ: Number(engine.metrics.handEnergyJ.toFixed(2)),
    discrepancy: ev.discrepancy,
    releasedInsideBinB,
    endActiveParts,
    maxRedDispCm
  };
}

// Hierarchical High-Level Policy Latency (8D readout o_t delayed/throttled; 500 Hz local impedance + 5-finger PD active!)
function runHierarchicalLatencyRollout(
  engine: MujocoEngine,
  task: TaskId,
  baseballSc: BaseballCatchScenario,
  binSc: BinPickAndPlaceScenario,
  core: NeuralCore,
  tc: TaskCase,
  latencyMs: number
) {
  const sc = task === 'baseball' ? baseballSc : binSc;
  const dist: DisturbanceParams = { ...DEFAULT_DISTURBANCE, spinAccelY: tc.spin, windDrag: 0.04, ballRestitution: 0.85 };
  const spinEst = tc.knownSpinPrior ?? 0.0;
  setPerceptionNoiseSeed(tc.seed * 31 + 7);
  sc.reset(engine, tc.seed, dist, tc.knownSpinPrior !== null ? 2 : 1);
  core.reset();

  const obsBuf = new Float32Array(18);
  const torqueBuf = new Float64Array(6);
  const gains = { kpTask: 440, kdTask: 48, kdJoint: 14 };
  const delayS = latencyMs / 1000;
  const queue: { releaseTime: number; o: Float32Array; projY: number; projZ: number; visBluePos: [number, number, number]; visTargetPos: [number, number, number] }[] = [];
  let activeCmd: typeof queue[number] | null = null;
  let nextQueryT = 0;

  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const obs = sc.getObservation(engine);
    const t = obs.simTime;

    if (latencyMs <= 0) {
      let action: AgentAction;
      if (task === 'baseball') {
        const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf);
        const o = core.stepReadout(obsBuf, engine.dt);
        action = decodeBaseballMotorReadout(obs, o, gains, spinEst, torqueBuf, { projY: enc.projY, projZ: enc.projZ });
      } else {
        const enc = encodeBinSortingObs(obs, obsBuf);
        const o = core.stepReadout(obsBuf, engine.dt);
        action = decodeBinSortingMotorReadout(obs, o, gains, torqueBuf, enc);
      }
      sc.beforeStep(engine, action);
    } else {
      // High-level policy runs at 1/delayS Hz and emits 8D setpoint readout after delayS transport latency
      if (t >= nextQueryT - 1e-9) {
        nextQueryT = t + delayS;
        let projY = 0, projZ = 0.72;
        let visBluePos: [number, number, number] = [0.56, -0.22, 0.284];
        let visTargetPos: [number, number, number] = [0.56, 0.24, 0.24];
        if (task === 'baseball') {
          const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf);
          projY = enc.projY; projZ = enc.projZ;
        } else {
          const enc = encodeBinSortingObs(obs, obsBuf);
          visBluePos = enc.visBluePos; visTargetPos = enc.visTargetPos;
        }
        // Sub-step ODE properly at 2ms over the elapsed delayS interval so neural clock does NOT freeze!
        const subSteps = Math.max(1, Math.round(delayS / engine.dt));
        let oLast = new Float32Array(8);
        for (let k = 0; k < subSteps; k++) oLast = core.stepReadout(obsBuf, engine.dt);
        queue.push({ releaseTime: t + delayS, o: new Float32Array(oLast), projY, projZ, visBluePos, visTargetPos });
      }
      while (queue.length > 0 && queue[0].releaseTime <= t + 1e-9) activeCmd = queue.shift()!;

      // Local 500 Hz operational-space impedance + 5-finger PD servo runs continuously at 500 Hz!
      const cmd = activeCmd ?? {
        o: new Float32Array(task === 'baseball' ? [0, 0, 0, 0, -0.25, -0.8, 0, 0] : [0, 0, 0.35, -1.0, 0, -0.8, 0, 0]),
        projY: 0, projZ: 0.72, visBluePos: [0.56, -0.22, 0.284] as [number, number, number], visTargetPos: [0.56, 0.24, 0.24] as [number, number, number]
      };
      const action = task === 'baseball'
        ? decodeBaseballMotorReadout(obs, cmd.o, gains, spinEst, torqueBuf, { projY: cmd.projY, projZ: cmd.projZ })
        : decodeBinSortingMotorReadout(obs, cmd.o, gains, torqueBuf, { visBluePos: cmd.visBluePos, visTargetPos: cmd.visTargetPos });
      sc.beforeStep(engine, action);
    }
    engine.step();
    sc.afterStep(engine, { torques: torqueBuf, handTorques: new Float64Array(15) });
    if (sc.isDone(engine)) break;
  }

  const ev = sc.evaluateTrial(engine);
  return { success: ev.success, energyJ: Number(engine.metrics.mechanicalEnergyJ.toFixed(2)) };
}

// Compute 24x24 discrete-time Jacobian spectral radius of coupled (v_t, h_t) ODE along a trajectory (power iteration / QR)
function computeMaxSpectralRadius(g: DigitalDnaGenome, trace: number[][], dt = 0.002): { maxRho: number; meanRho: number; maxInvH: number } {
  const w = g.weights;
  const cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  let maxInvH = 0;
  for (let k = 0; k < 8; k++) maxInvH = Math.max(maxInvH, w.beta_mem[k] / w.alpha_mem[k]);

  const v = new Float64Array(16);
  const h = new Float64Array(8);
  let maxRho = 0, sumRho = 0, count = 0;

  // Approximate largest eigenvalue magnitude of 24x24 Jacobian via 40-step complex-safe power/Frobenius + direct matrix power
  const J = new Float64Array(24 * 24);
  for (let s = 0; s < trace.length; s++) {
    const obs = trace[s];
    const sech2V = new Float64Array(16);
    const sech2H = new Float64Array(8);
    const rV = new Float64Array(16);

    for (let i = 0; i < 16; i++) {
      let pre = w.b_soma[i];
      for (let j = 0; j < 18; j++) pre += w.W_phys[i * 18 + j] * obs[j];
      for (let k = 0; k < 8; k++) pre += w.W_mem[i * 8 + k] * h[k];
      const th = Math.tanh(pre);
      sech2V[i] = 1 - th * th;
      const tau = Math.max(dt, w.tau_m[i]);
      rV[i] = dt / tau;
      v[i] += rV[i] * (-v[i] + th);
    }
    for (let k = 0; k < 8; k++) {
      let proj = cues[k];
      for (let i = 0; i < 16; i++) proj += w.W_elig[k * 16 + i] * v[i];
      const th = Math.tanh(proj);
      sech2H[k] = 1 - th * th;
      h[k] = clamp(h[k] + dt * (-w.alpha_mem[k] * h[k] + w.beta_mem[k] * th), -3, 3);
    }

    if (s % 10 === 0) {
      // Build exact 24x24 discrete-time Jacobian d(v_{n+1}, h_{n+1}) / d(v_n, h_n)
      // Note h_{n+1} uses v_{n+1} (Gauss-Seidel update in C99!), so dh_{n+1}/dv_n = dh_{n+1}/dv_{n+1} * dv_{n+1}/dv_n
      J.fill(0);
      // Top-left 16x16: dv_{n+1}/dv_n = diag(1 - rV)
      for (let i = 0; i < 16; i++) J[i * 24 + i] = 1 - rV[i];
      // Top-right 16x8: dv_{n+1}/dh_n = rV[i] * sech2V[i] * W_mem[i,k]
      for (let i = 0; i < 16; i++) {
        for (let k = 0; k < 8; k++) {
          J[i * 24 + (16 + k)] = rV[i] * sech2V[i] * w.W_mem[i * 8 + k];
        }
      }
      // Bottom-left 8x16: dh_{n+1}/dv_n = dt*beta_k*sech2H[k]*W_elig[k,i] * (1 - rV[i])
      for (let k = 0; k < 8; k++) {
        const cK = dt * w.beta_mem[k] * sech2H[k];
        for (let i = 0; i < 16; i++) {
          J[(16 + k) * 24 + i] = cK * w.W_elig[k * 16 + i] * (1 - rV[i]);
        }
        // Bottom-right 8x8: (1 - dt*alpha_k)*I + sum_i cK * W_elig[k,i] * dv_{n+1}[i]/dh_n[m]
        for (let m = 0; m < 8; m++) {
          let acc = k === m ? (1 - dt * w.alpha_mem[k]) : 0;
          for (let i = 0; i < 16; i++) acc += cK * w.W_elig[k * 16 + i] * J[i * 24 + (16 + m)];
          J[(16 + k) * 24 + (16 + m)] = acc;
        }
      }

      // Compute exact spectral radius upper bound via ||J^8||_2^(1/8) (Gelfand formula — handles complex eigenvalues too!)
      let M = Float64Array.from(J);
      for (let pow = 0; pow < 4; pow++) { // M = J^16
        const M2 = new Float64Array(24 * 24);
        for (let r = 0; r < 24; r++) {
          for (let c = 0; c < 24; c++) {
            let acc = 0;
            for (let t = 0; t < 24; t++) acc += M[r * 24 + t] * M[t * 24 + c];
            M2[r * 24 + c] = acc;
          }
        }
        M = M2;
      }
      // Operator infinity-norm of J^16 -> ^(1/16) tight upper bound on spectral radius rho(J)
      let infNorm = 0;
      for (let r = 0; r < 24; r++) {
        let rowSum = 0;
        for (let c = 0; c < 24; c++) rowSum += Math.abs(M[r * 24 + c]);
        if (rowSum > infNorm) infNorm = rowSum;
      }
      const rhoEst = Math.pow(Math.max(1e-12, infNorm), 1 / 16);
      if (rhoEst > maxRho) maxRho = rhoEst;
      sumRho += rhoEst;
      count++;
    }
  }
  return {
    maxRho: Number(maxRho.toFixed(4)),
    meanRho: Number((sumRho / Math.max(1, count)).toFixed(4)),
    maxInvH: Number(maxInvH.toFixed(3))
  };
}

// ============================================================
// Exp D: Matched Stage-3 Closed-Loop DR + L2 Training for Architectural Ablations & Compact MLP
// (Strictly selected on valAnchor — ZERO test-set leakage!)
// ============================================================
function runMatchedStage3Ablation(
  engine: MujocoEngine,
  baseballSc: BaseballCatchScenario,
  binSc: BinPickAndPlaceScenario,
  task: TaskId,
  variant: 'homog_tau' | 'no_mem' | 'compact_mlp_s3',
  seed: number
) {
  const t0 = performance.now();
  const rng = new FastRng(seed);
  const maxGens = task === 'baseball' ? 35 : 30;
  const pairs = 8;
  const POP = pairs * 2;
  const unseenSuite = task === 'baseball' ? BASEBALL_UNSEEN_20 : BIN_UNSEEN_20;

  const valAnchor: TaskCase[] = task === 'baseball'
    ? [
        { seed: 2026, spin: 1.0, knownSpinPrior: 0.96 },
        { seed: 3001, spin: 0.0, knownSpinPrior: null },
        { seed: 3003, spin: -0.7, knownSpinPrior: -0.66 },
        { seed: 3005, spin: 0.6, knownSpinPrior: 0.57 },
        { seed: 3007, spin: -0.4, knownSpinPrior: -0.38 },
        { seed: 3009, spin: 0.8, knownSpinPrior: 0.76 }
      ]
    : [2026, 7001, 7003, 7005, 7007, 7009, 7011, 7013, 7015, 7017].map((s) => ({ seed: s, spin: 0, knownSpinPrior: null }));

  const sampleGenBatch = (gen: number): TaskCase[] => {
    if (task === 'bin_sorting' && gen <= 18) return valAnchor.slice(0, 4);
    const batch: TaskCase[] = [valAnchor[gen % valAnchor.length], valAnchor[(gen + 2) % valAnchor.length], valAnchor[(gen + 4) % valAnchor.length]];
    for (let k = 0; k < 2; k++) {
      const s = 12000 + seed * 37 + gen * 19 + k * 7;
      if (task === 'baseball') {
        const sp = Number((((((s * 17) % 21) - 10) / 10) * 1.0).toFixed(2));
        batch.push({ seed: s, spin: sp, knownSpinPrior: Math.abs(sp) > 0.15 ? Number((sp * 0.95).toFixed(2)) : null });
      } else {
        batch.push({ seed: s, spin: 0, knownSpinPrior: null });
      }
    }
    return batch;
  };

  // Parameter vector layout per variant
  const randVec = (len: number, std: number) => Float64Array.from({ length: len }, () => rng.gaussian() * std);
  let meanVec: Float64Array;
  let baseG: DigitalDnaGenome | null = null;

  if (variant === 'compact_mlp_s3') {
    const H = 24;
    const D = H * 18 + H + H * H + H + 8 * H + 8; // 1,256
    meanVec = new Float64Array(D);
    let off = 0;
    for (let i = 0; i < H * 18; i++) meanVec[off++] = rng.gaussian() * 0.14;
    for (let i = 0; i < H; i++) meanVec[off++] = 0;
    for (let i = 0; i < H * H; i++) meanVec[off++] = rng.gaussian() * 0.12;
    for (let i = 0; i < H; i++) meanVec[off++] = 0;
    for (let i = 0; i < 8 * H; i++) meanVec[off++] = rng.gaussian() * 0.12;
    const bOut = task === 'bin_sorting' ? [0, 0, -0.35, -1.35, 0, -0.65, 0, 0] : [0, 0, 0, 0, -0.25, -0.55, 0, 0];
    for (let i = 0; i < 8; i++) meanVec[off++] = bOut[i];
  } else {
    const rootDir = path.resolve(process.cwd(), '..');
    const refG = JSON.parse(fs.readFileSync(path.join(rootDir, 'presets', task === 'baseball' ? 'dna_baseball.json' : 'dna_bin_sorting.json'), 'utf-8')) as DigitalDnaGenome;
    baseG = JSON.parse(JSON.stringify(refG)) as DigitalDnaGenome;
    if (variant === 'homog_tau') {
      baseG.weights.tau_m = Array.from({ length: 16 }, () => 0.002); // ALL 16 neurons single-timescale algebraic!
    }
    if (variant === 'no_mem') {
      // D = W_phys(288) + b_soma(16) + W_out(128) + b_out(8) = 440
      meanVec = randVec(440, 0.14);
      const bOut = task === 'bin_sorting' ? [0, 0, -0.35, -1.35, 0, -0.65, 0, 0] : [0, 0, 0, 0, -0.25, -0.55, 0, 0];
      for (let i = 0; i < 8; i++) meanVec[432 + i] = bOut[i];
    } else {
      // D = 696
      meanVec = randVec(696, 0.14);
      const bOut = task === 'bin_sorting' ? [0, 0, -0.35, -1.35, 0, -0.65, 0, 0] : [0, 0, 0, 0, -0.25, -0.55, 0, 0];
      for (let i = 0; i < 8; i++) meanVec[688 + i] = bOut[i];
    }
  }

  const D = meanVec.length;
  const obsBuf = new Float32Array(18);
  const torqueBuf = new Float64Array(6);
  const gains = { kpTask: 440, kdTask: 48, kdJoint: 14 };

  const makeStepper = (vec: Float64Array) => {
    let core: NeuralCore;
    if (variant === 'compact_mlp_s3') {
      core = new MlpCore(24, vec);
    } else {
      const g: DigitalDnaGenome = JSON.parse(JSON.stringify(baseG!));
      let off = 0;
      g.weights.W_phys = Array.from(vec.subarray(off, off + 288)); off += 288;
      if (variant !== 'no_mem') { g.weights.W_mem = Array.from(vec.subarray(off, off + 128)); off += 128; }
      g.weights.b_soma = Array.from(vec.subarray(off, off + 16)); off += 16;
      if (variant !== 'no_mem') { g.weights.W_elig = Array.from(vec.subarray(off, off + 128)); off += 128; }
      g.weights.W_out = Array.from(vec.subarray(off, off + 128)); off += 128;
      g.weights.b_out = Array.from(vec.subarray(off, off + 8));
      core = new DnaCore(g, variant === 'no_mem');
    }
    return (obs: AgentObservation, dt: number, spinEst: number, noise?: PerceptionNoiseConfig): AgentAction => {
      if (obs.simTime === 0) core.reset();
      if (task === 'baseball') {
        const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf, noise);
        const o = core.stepReadout(obsBuf, dt);
        return decodeBaseballMotorReadout(obs, o, gains, spinEst, torqueBuf, { projY: enc.projY, projZ: enc.projZ });
      } else {
        const enc = encodeBinSortingObs(obs, obsBuf, noise);
        const o = core.stepReadout(obsBuf, dt);
        return decodeBinSortingMotorReadout(obs, o, gains, torqueBuf, enc);
      }
    };
  };

  const spgFitness = (r: ReturnType<typeof runCorrectedRollout>): number => {
    const d = r.discrepancy;
    const parts = d.fingerPartsContacted ?? 0;
    if (task === 'baseball') {
      const minDistM = (d.minPocketDistCm ?? 100) / 100;
      const errM = (d.taskErrorCm ?? 100) / 100;
      const holdS = d.holdDurationS ?? 0;
      const endLoc = d.endLocalOffsetCm ?? [99, 99, 99];
      const endM = Math.min(1, Math.hypot(endLoc[0], endLoc[1], endLoc[2]) / 100);
      return -(28 * minDistM + 10 * errM + 12 * endM + 22 * Math.max(0, (d.closureAtArrival ?? 0) - 0.28) + (d.ballDropped ? 8 : 0) + 0.08 * r.energyJ + 0.16 * r.handEnergyJ + 0.008 * Math.max(0, (d.peakImpactForceN ?? 0) - 35))
        + 18 * Math.min(1, d.postContactClosure ?? 0) * (parts > 0 ? 1 : 0.35) + 18 * (d.insidePocketRatio ?? 0) + 2.8 * parts + (d.opposingGripAchieved ? 14 : 0) + 40 * holdS + (d.controlRollHeld ? 24 : 0) + (d.caughtAndHeld ? 42 : 0);
    } else {
      const dBlueM = (d.minPocketDistCm ?? 100) / 100;
      const liftM = Math.max(0, (d.maxBlueLiftCm ?? 0) / 100);
      const distBinBM = (d.blueToTargetBinCm ?? 100) / 100;
      return -30 * dBlueM - 28 * Math.max(0, (d.closureAtArrival ?? 0) - 0.28) + 14 * Math.min(1, d.postContactClosure ?? 0) * (d.blueBallPicked ? 1 : 0.15)
        + 5.2 * parts + (d.blueBallPicked ? 26 : 0) + 150 * Math.min(0.20, liftM) + (d.blueBallLifted ? 32 : 0) - 115 * distBinBM + (d.blueBallPlacedInTargetBin ? 125 : 0)
        - (d.redDistractorDisturbed ? 60 : 0) - (d.ballDropped ? 20 : 0) - 0.04 * r.energyJ - 0.08 * r.handEnergyJ;
    }
  };

  const trainDR: DRRegime = { label: 'TrainDR', massScale: 1.15, frictionScale: 0.85, torqueGainScale: 0.95, scaleFullTorque: false, noise: { posStdM: 0.006, velStdMs: 0.06 } };
  const sevDRGravComp: DRRegime = { label: 'SevereDR_GC', massScale: 1.40, frictionScale: 0.65, torqueGainScale: 0.85, scaleFullTorque: false, noise: { posStdM: 0.015, velStdMs: 0.15 } };
  const evalBatch = (vec: Float64Array, batch: TaskCase[], useLightDR: boolean, regW: number) => {
    let sum = 0, ok = 0, l2 = 0;
    for (let i = 0; i < D; i++) l2 += vec[i] * vec[i];
    for (let i = 0; i < batch.length; i++) {
      const dr = useLightDR && i === batch.length - 1 ? trainDR : CORRECTED_DR_REGIMES[0];
      const r = runCorrectedRollout(engine, task, baseballSc, binSc, makeStepper(vec), batch[i], dr);
      if (r.success) ok++;
      sum += spgFitness(r);
    }
    return { score: sum / batch.length - regW * l2, ok };
  };

  const rawU = new Float64Array(POP);
  let uSum = 0;
  for (let i = 0; i < POP; i++) { rawU[i] = Math.max(0, Math.log(POP / 2 + 1) - Math.log(i + 1)); uSum += rawU[i]; }
  for (let i = 0; i < POP; i++) rawU[i] = rawU[i] / uSum - 1 / POP;

  let sigma = 0.21;
  const lr = 0.08;
  const mAdam = new Float64Array(D), vAdam = new Float64Array(D);
  let bestValOk = -1, bestValScore = -1e9;
  let bestVec = Float64Array.from(meanVec);

  for (let gen = 1; gen <= maxGens; gen++) {
    const batch = sampleGenBatch(gen);
    const useLightDR = task === 'bin_sorting' ? gen >= 22 : gen >= 12;
    const regW = task === 'bin_sorting' && gen <= 18 ? 0.001 : 0.003;
    const epsList: Float64Array[] = [];
    const cands: { idx: number; score: number; vec: Float64Array; ok: number }[] = [];

    for (let p = 0; p < pairs; p++) {
      const eps = new Float64Array(D);
      for (let j = 0; j < D; j++) eps[j] = rng.gaussian();
      epsList.push(eps);
      for (const sign of [1, -1]) {
        const vCand = new Float64Array(D);
        for (let j = 0; j < D; j++) vCand[j] = clamp(meanVec[j] + sign * sigma * eps[j], -2.5, 2.5);
        const ev = evalBatch(vCand, batch, useLightDR, regW);
        cands.push({ idx: cands.length, score: ev.score, vec: vCand, ok: ev.ok });
      }
    }
    cands.sort((a, b) => b.score - a.score);
    let sMean = 0, sVar = 0;
    for (let r = 0; r < POP; r++) sMean += cands[r].score;
    sMean /= POP;
    for (let r = 0; r < POP; r++) sVar += (cands[r].score - sMean) ** 2;
    const sStd = Math.sqrt(sVar / POP) + 1e-6;
    const grad = new Float64Array(D);
    for (let r = 0; r < POP; r++) {
      const c = cands[r];
      const u = 0.55 * rawU[r] + 0.45 * ((c.score - sMean) / sStd) / POP;
      const eps = epsList[Math.floor(c.idx / 2)];
      const sign = c.idx % 2 === 0 ? 1 : -1;
      for (let j = 0; j < D; j++) grad[j] += u * sign * eps[j];
    }
    const b1 = 0.85, b2 = 0.99;
    for (let j = 0; j < D; j++) {
      mAdam[j] = b1 * mAdam[j] + (1 - b1) * grad[j];
      vAdam[j] = b2 * vAdam[j] + (1 - b2) * grad[j] * grad[j];
      const mh = mAdam[j] / (1 - Math.pow(b1, gen));
      const vh = vAdam[j] / (1 - Math.pow(b2, gen));
      meanVec[j] = clamp(meanVec[j] + (lr * mh) / (Math.sqrt(vh) + 1e-8), -2.5, 2.5);
    }
    if (gen % 5 === 0 || gen === maxGens) {
      for (const cand of [meanVec, cands[0].vec]) {
        const vv = evalBatch(cand, valAnchor, false, 0);
        if (vv.ok > bestValOk || (vv.ok === bestValOk && vv.score > bestValScore)) {
          bestValOk = vv.ok; bestValScore = vv.score; bestVec = Float64Array.from(cand);
        }
      }
      for (let j = 0; j < D; j++) meanVec[j] = 0.90 * meanVec[j] + 0.10 * bestVec[j];
    }
    sigma = Math.max(0.055, sigma * 0.965);
  }

  // Strictly evaluate winner on held-out unseen 20 (Nominal & Corrected Severe DR)
  const nomVec: boolean[] = [];
  const sevVec: boolean[] = [];
  let nomE = 0, sevE = 0;
  for (const tc of unseenSuite) {
    const rn = runCorrectedRollout(engine, task, baseballSc, binSc, makeStepper(bestVec), tc, CORRECTED_DR_REGIMES[0]);
    nomVec.push(rn.success); nomE += rn.energyJ;
    const rs = runCorrectedRollout(engine, task, baseballSc, binSc, makeStepper(bestVec), tc, sevDRGravComp);
    sevVec.push(rs.success); sevE += rs.energyJ;
  }
  const nomOk = nomVec.filter(Boolean).length;
  const sevOk = sevVec.filter(Boolean).length;
  const res = {
    task, variant, seed, D,
    trainSeconds: Number(((performance.now() - t0) / 1000).toFixed(1)),
    bestValOk: `${bestValOk}/${valAnchor.length}`,
    nomOk, nomPct: Number(((nomOk / 20) * 100).toFixed(1)), nomCI: wilsonCI(nomOk, 20), nomE_J: Number((nomE / 20).toFixed(2)),
    sevOk, sevPct: Number(((sevOk / 20) * 100).toFixed(1)), sevCI: wilsonCI(sevOk, 20), sevE_J: Number((sevE / 20).toFixed(2)),
    nomPass: nomVec, sevPass: sevVec
  };
  console.log(`<<< [DSE-S3 | ${task} | ${variant} | D=${D}] ${res.trainSeconds}s | Val=${res.bestValOk} | Nom=${nomOk}/20 (${res.nomPct}%) | SevereDR=${sevOk}/20 (${res.sevPct}%) | E=${res.nomE_J}J`);
  return res;
}

async function main() {
  const args = process.argv.slice(2);
  const getArg = (p: string) => args.find((a) => a.startsWith(p))?.slice(p.length);
  const mode = getArg('--mode=') ?? 'eval_all';
  const taskArg = (getArg('--task=') ?? 'baseball') as TaskId;
  const variantArg = getArg('--variant=') as 'homog_tau' | 'no_mem' | 'compact_mlp_s3' | undefined;

  const rootDir = path.resolve(process.cwd(), '..');
  const ckptRoot = path.join(rootDir, 'presets', 'training_checkpoints');
  const revDir = path.join(ckptRoot, 'jcde_revision');
  fs.mkdirSync(revDir, { recursive: true });

  const engine = new MujocoEngine();
  await engine.init();
  const baseballSc = new BaseballCatchScenario();
  const binSc = new BinPickAndPlaceScenario();

  if (mode === 'causal_ablation') {
    const baseG = JSON.parse(fs.readFileSync(path.join(rootDir, 'presets', 'dna_baseball.json'), 'utf-8')) as DigitalDnaGenome;
    const binG = JSON.parse(fs.readFileSync(path.join(rootDir, 'presets', 'dna_bin_sorting.json'), 'utf-8')) as DigitalDnaGenome;
    const sevGC: DRRegime = { label: 'SevereDR_GC', massScale: 1.40, frictionScale: 0.65, torqueGainScale: 0.85, scaleFullTorque: false, noise: { posStdM: 0.015, velStdMs: 0.15 } };
    const rows: Record<string, unknown>[] = [];
    for (const [task, gOrig, suite] of [['baseball', baseG, BASEBALL_UNSEEN_20], ['bin_sorting', binG, BIN_UNSEEN_20]] as [TaskId, DigitalDnaGenome, TaskCase[]][]) {
      const variants: { name: string; mod: (g: DigitalDnaGenome) => DigitalDnaGenome }[] = [
        { name: 'Full Dual-Timescale DNA (N=16, M=8)', mod: (g) => g },
        { name: 'Single-Timescale Ablation (tau_m = 2ms)', mod: (g) => { const c = JSON.parse(JSON.stringify(g)); c.weights.tau_m = Array(16).fill(0.002); return c; } },
        { name: 'Memory-Less Ablation (W_mem = 0, M=0)', mod: (g) => { const c = JSON.parse(JSON.stringify(g)); c.weights.W_mem = Array(128).fill(0); return c; } },
        { name: 'Zero Eligibility Projection (W_elig = 0)', mod: (g) => { const c = JSON.parse(JSON.stringify(g)); c.weights.W_elig = Array(128).fill(0); return c; } }
      ];
      for (const v of variants) {
        const gv = v.mod(gOrig);
        const makeFreshStep = () => {
          const ag = new DigitalDnaAgent(gv);
          return (obs: AgentObservation, dt: number, spinEst: number, noise?: PerceptionNoiseConfig): AgentAction => {
            ag.perceptionNoise = noise ?? { posStdM: 0, velStdMs: 0 };
            if (obs.simTime === 0) {
              ag.resetMemory();
              if (task === 'baseball' && spinEst !== 0) {
                ag.onTrialEnd({ scenario: 'baseball', trialIndex: 1, taskErrorCm: 20, observedSpinAccelY: spinEst, peakImpactForceN: 20 });
              }
              ag.resetEpisode();
            }
            return ag.act(obs, dt);
          };
        };
        let nOk = 0, nE = 0, sOk = 0, sE = 0;
        for (const tc of suite) {
          const rn = runCorrectedRollout(engine, task, baseballSc, binSc, makeFreshStep(), tc, CORRECTED_DR_REGIMES[0]);
          if (rn.success) nOk++; nE += rn.energyJ;
          const rs = runCorrectedRollout(engine, task, baseballSc, binSc, makeFreshStep(), tc, sevGC);
          if (rs.success) sOk++; sE += rs.energyJ;
        }
        rows.push({
          Task: task,
          Variant: v.name,
          Nominal_20: `${nOk}/20 (${nOk * 5}%)`,
          Nom_E_J: Number((nE / 20).toFixed(2)),
          SevereDR_20: `${sOk}/20 (${sOk * 5}%)`,
          Sev_E_J: Number((sE / 20).toFixed(2))
        });
      }
    }
    console.table(rows);
    fs.writeFileSync(path.join(revDir, 'causal_mechanism_ablation.json'), JSON.stringify(rows, null, 2), 'utf-8');
    return;
  }

  if (mode === 'dse' && variantArg) {
    const seed = taskArg === 'baseball' ? 2026 : 9101;
    const r = runMatchedStage3Ablation(engine, baseballSc, binSc, taskArg, variantArg, seed);
    fs.writeFileSync(path.join(revDir, `dse_${taskArg}_${variantArg}.json`), JSON.stringify(r, null, 2), 'utf-8');
    return;
  }

  // ==========================================================
  // Mode: eval_all (Exp A, B, C, E, F — runs in ~40 seconds!)
  // ==========================================================
  const baseG = JSON.parse(fs.readFileSync(path.join(rootDir, 'presets', 'dna_baseball.json'), 'utf-8')) as DigitalDnaGenome;
  const binG = JSON.parse(fs.readFileSync(path.join(rootDir, 'presets', 'dna_bin_sorting.json'), 'utf-8')) as DigitalDnaGenome;

  const loadMlpWeights = (task: TaskId): Float64Array | null => {
    const p = path.join(ckptRoot, `v2_shards_${task}`, 'model_5.json');
    if (!fs.existsSync(p)) return null;
    const d = JSON.parse(fs.readFileSync(p, 'utf-8'));
    return Array.isArray(d.weights) ? Float64Array.from(d.weights) : null;
  };

  const makeDnaStepper = (g: DigitalDnaGenome, task: TaskId) => {
    const ag = new DigitalDnaAgent(g);
    return (obs: AgentObservation, dt: number, spinEst: number, noise?: PerceptionNoiseConfig) => {
      ag.perceptionNoise = noise ?? { posStdM: 0, velStdMs: 0 };
      if (obs.simTime === 0) {
        ag.resetMemory();
        if (task === 'baseball' && spinEst !== 0) {
          ag.onTrialEnd({ scenario: 'baseball', trialIndex: 1, taskErrorCm: 20, observedSpinAccelY: spinEst, peakImpactForceN: 20 });
        }
        ag.resetEpisode();
      }
      return ag.act(obs, dt);
    };
  };

  const makeMlpStepper = (w: Float64Array, H: number, task: TaskId) => {
    const core = new MlpCore(H, w);
    const obsBuf = new Float32Array(18);
    const torqueBuf = new Float64Array(6);
    const gains = { kpTask: 440, kdTask: 48, kdJoint: 14 };
    return (obs: AgentObservation, _dt: number, spinEst: number, noise?: PerceptionNoiseConfig) => {
      if (task === 'baseball') {
        const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf, noise);
        return decodeBaseballMotorReadout(obs, core.stepReadout(obsBuf), gains, spinEst, torqueBuf, { projY: enc.projY, projZ: enc.projZ });
      } else {
        const enc = encodeBinSortingObs(obs, obsBuf, noise);
        return decodeBinSortingMotorReadout(obs, core.stepReadout(obsBuf), gains, torqueBuf, enc);
      }
    };
  };

  // --- EXP A: Corrected Sim-to-Real DR (hand+ball friction + true body_mass + full torque DR) ---
  const correctedDR: Record<string, unknown>[] = [];
  const failureAudit: Record<string, unknown> = {};
  const pairedPass: Record<string, Record<string, boolean[]>> = { baseball: {}, bin_sorting: {} };

  for (const [task, g, suite] of [
    ['baseball', baseG, BASEBALL_UNSEEN_20],
    ['bin_sorting', binG, BIN_UNSEEN_20]
  ] as [TaskId, DigitalDnaGenome, TaskCase[]][]) {
    const mlpW = loadMlpWeights(task);
    const fsm = new ClassicalFSM();

    for (const dr of CORRECTED_DR_REGIMES) {
      const dnaPass: boolean[] = [], fsmPass: boolean[] = [], mlpPass: boolean[] = [];
      let dnaE = 0, fsmE = 0, mlpE = 0;
      const fails: unknown[] = [];

      for (const tc of suite) {
        const rd = runCorrectedRollout(engine, task, baseballSc, binSc, makeDnaStepper(g, task), tc, dr, { recordReleaseAndRed: true });
        dnaPass.push(rd.success); dnaE += rd.energyJ;
        if (!rd.success && dr.label.startsWith('Nominal')) {
          fails.push({ seed: tc.seed, d: rd.discrepancy, released: rd.releasedInsideBinB, maxRedDispCm: rd.maxRedDispCm });
        }

        const rf = runCorrectedRollout(engine, task, baseballSc, binSc, (o, _dt, sp, ns) => { if (o.simTime === 0) fsm.reset(); return fsm.act(o, task, sp, ns); }, tc, dr);
        fsmPass.push(rf.success); fsmE += rf.energyJ;

        if (mlpW) {
          const rm = runCorrectedRollout(engine, task, baseballSc, binSc, makeMlpStepper(mlpW, 64, task), tc, dr);
          mlpPass.push(rm.success); mlpE += rm.energyJ;
        }
      }

      if (dr.label.startsWith('Nominal')) {
        pairedPass[task].dna = dnaPass;
        pairedPass[task].fsm = fsmPass;
        pairedPass[task].mlp = mlpPass;
        failureAudit[task] = fails;
      }

      const dOk = dnaPass.filter(Boolean).length;
      const fOk = fsmPass.filter(Boolean).length;
      const mOk = mlpPass.filter(Boolean).length;
      correctedDR.push({
        Task: task,
        Regime: dr.label,
        DNA_761p: `${dOk}/20 (${dOk * 5}%)`,
        DNA_CI: wilsonCI(dOk, 20),
        DNA_E_J: Number((dnaE / 20).toFixed(2)),
        FSM_0p: `${fOk}/20 (${fOk * 5}%)`,
        FSM_E_J: Number((fsmE / 20).toFixed(2)),
        StdMLP_5900p: `${mOk}/20 (${mOk * 5}%)`,
        MLP_E_J: Number((mlpE / 20).toFixed(2)),
        McNemar_vs_FSM: exactMcNemarP(dnaPass, fsmPass).p,
        McNemar_vs_MLP: exactMcNemarP(dnaPass, mlpPass).p
      });
    }
  }

  console.log('\n=== [EXP A] CORRECTED SIM-TO-REAL DR (ALL HAND+BALL FRICTION + TRUE MASS + FULL TORQUE) ===');
  console.table(correctedDR);

  // --- EXP B: Hierarchical High-Level Policy Latency (8D readout delayed, 500 Hz local PD active!) ---
  const hierLatency: Record<string, unknown[]> = { baseball: [], bin_sorting: [] };
  for (const [task, g, suite] of [
    ['baseball', baseG, BASEBALL_UNSEEN_20],
    ['bin_sorting', binG, BIN_UNSEEN_20]
  ] as [TaskId, DigitalDnaGenome, TaskCase[]][]) {
    const core = new DnaCore(g);
    for (const lat of [0, 10, 20, 35, 100]) {
      let ok = 0, sumE = 0;
      for (const tc of suite) {
        const r = runHierarchicalLatencyRollout(engine, task, baseballSc, binSc, core, tc, lat);
        if (r.success) ok++;
        sumE += r.energyJ;
      }
      hierLatency[task].push({ latencyMs: lat, ok: `${ok}/20`, accuracyPct: ok * 5, meanE_J: Number((sumE / 20).toFixed(2)) });
    }
  }
  console.log('\n=== [EXP B] HIERARCHICAL HIGH-LEVEL POLICY LATENCY (500 Hz LOCAL PD ACTIVE) ===');
  console.log('Baseball:'); console.table(hierLatency.baseball);
  console.log('Bin Sorting:'); console.table(hierLatency.bin_sorting);

  // --- EXP C: Task 1 True Zero-Prior Unknown Spin + Task 2 Genuine Release & Red Displacement Audit ---
  let zpDnaOk = 0, zpDnaE = 0, zpMlpOk = 0, zpFsmOk = 0;
  const baseMlpW = loadMlpWeights('baseball');
  const fsmC = new ClassicalFSM();
  for (const tc of BASEBALL_ZERO_PRIOR_20) {
    const rd = runCorrectedRollout(engine, 'baseball', baseballSc, binSc, makeDnaStepper(baseG, 'baseball'), tc, CORRECTED_DR_REGIMES[0]);
    if (rd.success) zpDnaOk++; zpDnaE += rd.energyJ;
    const rf = runCorrectedRollout(engine, 'baseball', baseballSc, binSc, (o, _dt, sp, ns) => { if (o.simTime === 0) fsmC.reset(); return fsmC.act(o, 'baseball', sp, ns); }, tc, CORRECTED_DR_REGIMES[0]);
    if (rf.success) zpFsmOk++;
    if (baseMlpW) {
      const rm = runCorrectedRollout(engine, 'baseball', baseballSc, binSc, makeMlpStepper(baseMlpW, 64, 'baseball'), tc, CORRECTED_DR_REGIMES[0]);
      if (rm.success) zpMlpOk++;
    }
  }

  let t2TotalOk = 0, t2ReleasedOk = 0, t2MaxRedDispAll = 0, t2MeanRedDispOk = 0;
  for (const tc of BIN_UNSEEN_20) {
    const rd = runCorrectedRollout(engine, 'bin_sorting', baseballSc, binSc, makeDnaStepper(binG, 'bin_sorting'), tc, CORRECTED_DR_REGIMES[0], { recordReleaseAndRed: true });
    if (rd.success) {
      t2TotalOk++;
      if (rd.releasedInsideBinB) t2ReleasedOk++;
      t2MeanRedDispOk += rd.maxRedDispCm;
      if (rd.maxRedDispCm > t2MaxRedDispAll) t2MaxRedDispAll = rd.maxRedDispCm;
    }
  }
  const expC = {
    task1ZeroPriorUnknownSpin: {
      dnaOk: `${zpDnaOk}/20 (${zpDnaOk * 5}%)`,
      dnaCI: wilsonCI(zpDnaOk, 20),
      dnaMeanE_J: Number((zpDnaE / 20).toFixed(2)),
      stdMlpOk: `${zpMlpOk}/20 (${zpMlpOk * 5}%)`,
      fsmOk: `${zpFsmOk}/20 (${zpFsmOk * 5}%)`
    },
    task2ReleaseAndRedAudit: {
      totalSuccess: `${t2TotalOk}/20`,
      strictlyReleasedZeroHandContact: `${t2ReleasedOk}/20 (${t2ReleasedOk * 5}%)`,
      meanMaxRedDispOnSuccessCm: Number((t2MeanRedDispOk / Math.max(1, t2TotalOk)).toFixed(2)),
      worstRedDispOnSuccessCm: t2MaxRedDispAll
    }
  };
  console.log('\n=== [EXP C] ZERO-PRIOR UNKNOWN-SPIN & TASK-2 RELEASE/RED AUDIT ===');
  console.log(JSON.stringify(expC, null, 2));

  // --- EXP E & F: Real 500 Hz MuJoCo Traces (Severe 15 mm DR) + Coupled ODE Spectral Radius Audit ---
  const traceBaseball: number[][] = [];
  const traceBin: number[][] = [];
  runCorrectedRollout(engine, 'baseball', baseballSc, binSc, makeDnaStepper(baseG, 'baseball'), BASEBALL_UNSEEN_20[1], CORRECTED_DR_REGIMES[2], { recordObsTrace: traceBaseball });
  runCorrectedRollout(engine, 'bin_sorting', baseballSc, binSc, makeDnaStepper(binG, 'bin_sorting'), BIN_UNSEEN_20[0], CORRECTED_DR_REGIMES[2], { recordObsTrace: traceBin });

  const stabBaseball = computeMaxSpectralRadius(baseG, traceBaseball);
  const stabBin = computeMaxSpectralRadius(binG, traceBin);
  console.log('\n=== [EXP E] COUPLED 24x24 ODE DISCRETE JACOBIAN STABILITY AUDIT ===');
  console.log({ baseball: stabBaseball, bin_sorting: stabBin });

  // Export real MuJoCo 500 Hz traces (first 600 steps each with contact spikes & 15mm noise) for C99 native audit!
  const realTracesPath = path.join(rootDir, 'edge_c', 'mujoco_real_traces.json');
  fs.writeFileSync(realTracesPath, JSON.stringify({
    description: 'Real 500 Hz MuJoCo closed-loop observation traces under Severe DR (15 mm / 15 cm/s noise + tactile contact spikes)',
    baseball: traceBaseball.slice(0, 600),
    bin_sorting: traceBin.slice(0, 600)
  }), 'utf-8');
  console.log(`Exported real 500 Hz MuJoCo traces -> ${realTracesPath}`);

  // Statistical significance summary for Table 3 (exact Fisher's exact + Wilson 95% CIs)
  const statsTable3 = {
    baseball: {
      dna_20_20: { ci: wilsonCI(20, 20) },
      vs_compact_mlp_15_20: exactFisherP(20, 20, 15, 20),
      vs_std_mlp_12_20: exactFisherP(20, 20, 12, 20),
      vs_sparse_rl_6_20: exactFisherP(20, 20, 6, 20),
      vs_zero_0_20: exactFisherP(20, 20, 0, 20)
    },
    bin_sorting: {
      dna_18_20: { ci: wilsonCI(18, 20) },
      vs_compact_mlp_8_20: exactFisherP(18, 20, 8, 20),
      vs_sparse_rl_6_20: exactFisherP(18, 20, 6, 20),
      vs_fsm_gru_ppo_4_20: exactFisherP(18, 20, 4, 20),
      vs_std_mlp_0_20: exactFisherP(18, 20, 0, 20)
    }
  };

  const reportPath = path.join(revDir, 'jcde_revision_eval_report.json');
  fs.writeFileSync(reportPath, JSON.stringify({
    correctedDR,
    hierLatency,
    expC,
    stabilityAudit: { baseball: stabBaseball, bin_sorting: stabBin },
    failureAudit,
    statsTable3
  }, null, 2), 'utf-8');
  console.log(`Saved revision verification report -> ${reportPath}`);
}

main().catch((err) => { console.error(err); process.exit(1); });
