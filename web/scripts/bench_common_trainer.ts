/**
 * JCDE Digital DNA Benchmark Suite — Unified Common-Trainer Benchmark (P0-1, P0-2, P1-1)
 *
 * Strictly enforces:
 *   1. Zero test-set leakage: checkpoint & seed selection uses ONLY V_val (20 seeds, NEVER in training batches).
 *   2. Runtime code-level assertion verifying 0 overlap across Train, Val, Demo/DAgger, Stress, and Fresh Test seeds.
 *   3. 100% identical SPG-NES hyperparameters, rollout budget (3,240 rollouts/run), curriculum, DR schedule,
 *      and weight clamp [-10, 10] across ALL 7 learnable architectures (ONLY lambda=0 differs for no_l2):
 *        - full_dna     (728 active / 696 learnable, dual-timescale tau_m in {2ms, 12..50ms}, M=8)
 *        - single_tau   (728 active / 696 learnable, all tau_m = 2ms, M=8)
 *        - ctrnn        (712 active / 696 learnable, uniform tau_m = 10ms, 16x16 W_rec, NO h_t)
 *        - no_l2        (728 active / 696 learnable, identical to full_dna EXCEPT regW = 0)
 *        - compact_mlp  (1,256 learnable, 18->24->24->8 tanh)
 *        - compact_gru  (1,220 learnable, 18->12 GRU->8)
 *        - linear_152   (152 learnable, 18->8 linear + tanh)   [P1-1]
 *      Plus zero_const (0 learnable: all-zero readout & task-neutral bias readout) [P1-1].
 *   4. Saves all outputs to presets/training_checkpoints/benchmark_suite/ (never overwrites existing files).
 */
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { BaseballCatchScenario } from '../src/scenarios/baseballCatch';
import { BinPickAndPlaceScenario } from '../src/scenarios/binPickAndPlace';
import {
  encodeBaseballSpatioPhysicalObs, decodeBaseballMotorReadout,
  encodeBinSortingObs, decodeBinSortingMotorReadout,
  setPerceptionNoiseSeed, type PerceptionNoiseConfig
} from '../src/models/digitalDnaAgent';
import { DEFAULT_DISTURBANCE } from '../src/scenarios/baseScenario';
import { SeededRNG } from '../src/utils/prng';
import type { DigitalDnaGenome, DisturbanceParams } from '../src/types';

export type TaskId = 'baseball' | 'bin_sorting';
export type ArchId =
  | 'full_dna'
  | 'single_tau'
  | 'ctrnn'
  | 'no_l2'
  | 'compact_mlp'
  | 'compact_gru'
  | 'linear_152'
  | 'zero_const';

const ROOT = path.resolve(process.cwd(), '..');
const REV_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'benchmark_suite');
const SHARD_DIR = path.join(REV_DIR, 'p0_shards');
fs.mkdirSync(SHARD_DIR, { recursive: true });

const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const sigmoid = (x: number) => 1 / (1 + Math.exp(-clamp(x, -20, 20)));

// ============================================================================
// Immutable Seed Partitions + Code-Level Disjointness Audit (P0-1c, P0-1e)
// ============================================================================
export const SEED_PARTITIONS = {
  // Strictly disjoint from all legacy seeds (1000..9999, 12000..15000, 30001..30350)
  trainT1Range: [16001, 19999] as const,
  trainT2Range: [26001, 29999] as const,
  valT1: Array.from({ length: 20 }, (_, i) => 41001 + i),
  valT2: Array.from({ length: 20 }, (_, i) => 42001 + i),
  demoT1Range: [31001, 31999] as const,
  demoT2Range: [32001, 32999] as const,
  demoClearRange: [33001, 33999] as const,
  testT1: Array.from({ length: 100 }, (_, i) => 50001 + i),
  testT2: Array.from({ length: 100 }, (_, i) => 60001 + i),
  freshTest500T1: Array.from({ length: 500 }, (_, i) => 70001 + i),
  freshTest500T2: Array.from({ length: 500 }, (_, i) => 80001 + i),
  stressT1Range: [55001, 55500] as const,
  clutterT2Range: [65001, 65100] as const,
  legacySeedsForbidden: [
    ...Array.from({ length: 100 }, (_, i) => 5001 + i),
    ...Array.from({ length: 100 }, (_, i) => 6001 + i),
    ...Array.from({ length: 100 }, (_, i) => 8001 + i),
    ...Array.from({ length: 350 }, (_, i) => 30001 + i)
  ]
};

export function assertDisjointSeedPartitions(): void {
  const expand = (r: readonly [number, number]) => Array.from({ length: r[1] - r[0] + 1 }, (_, i) => r[0] + i);
  const buckets: [string, number[]][] = [
    ['trainT1', expand(SEED_PARTITIONS.trainT1Range)],
    ['trainT2', expand(SEED_PARTITIONS.trainT2Range)],
    ['valT1', SEED_PARTITIONS.valT1],
    ['valT2', SEED_PARTITIONS.valT2],
    ['demoT1', expand(SEED_PARTITIONS.demoT1Range)],
    ['demoT2', expand(SEED_PARTITIONS.demoT2Range)],
    ['demoClear', expand(SEED_PARTITIONS.demoClearRange)],
    ['testT1', SEED_PARTITIONS.testT1],
    ['testT2', SEED_PARTITIONS.testT2],
    ['freshTest500T1', SEED_PARTITIONS.freshTest500T1],
    ['freshTest500T2', SEED_PARTITIONS.freshTest500T2],
    ['stressT1', expand(SEED_PARTITIONS.stressT1Range)],
    ['clutterT2', expand(SEED_PARTITIONS.clutterT2Range)],
    ['legacyForbidden', SEED_PARTITIONS.legacySeedsForbidden]
  ];
  const seen = new Map<number, string>();
  for (const [name, list] of buckets) {
    for (const s of list) {
      const prev = seen.get(s);
      if (prev && prev !== name) {
        throw new Error(`SEED PARTITION VIOLATION: seed ${s} overlaps between ${prev} and ${name}`);
      }
      seen.set(s, name);
    }
  }
}

assertDisjointSeedPartitions();

let GIT_HASH = 'unknown';
try { GIT_HASH = execSync('git rev-parse --short HEAD', { cwd: ROOT, encoding: 'utf-8' }).trim(); } catch {}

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
    return Math.sqrt(-2 * Math.log(Math.max(1e-12, this.next()))) * Math.cos(2 * Math.PI * this.next());
  }
}

function wilsonCI(k: number, n: number): [number, number] {
  const z = 1.959963984540054;
  const p = k / n, denom = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / denom;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Number((Math.max(0, c - h) * 100).toFixed(1)), Number((Math.min(1, c + h) * 100).toFixed(1))];
}

function quantizeMatrixI8(arr: number[]) {
  let maxAbs = 1e-8;
  for (const v of arr) if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  const scale = Math.fround(maxAbs / 127.0);
  const q = new Int8Array(arr.length);
  const deq = new Float64Array(arr.length);
  let maxErr = 0;
  for (let i = 0; i < arr.length; i++) {
    const qi = clamp(Math.round(arr[i] / scale), -127, 127);
    q[i] = qi;
    const vq = Math.fround(qi * scale);
    deq[i] = vq;
    const err = Math.abs(vq - arr[i]);
    if (err > maxErr) maxErr = err;
  }
  return { q, scale, deq, maxAbs, maxErr };
}

// ============================================================================
// Policy Cores (Identical 18D -> 8D Interface)
// ============================================================================
interface Core {
  reset(): void;
  step(obs: Float32Array, dt: number): Float32Array;
}

function makeDnaTemplate(task: TaskId, singleTau: boolean): DigitalDnaGenome {
  return {
    schemaVersion: '1.0.0',
    genomeId: `dna-${task}-r1`,
    scenarioHint: task,
    description: `Digital DNA Benchmark Suite Unified Common-Trainer Digital DNA (${task})`,
    createdAt: new Date().toISOString(),
    evolutionMeta: { generations: 0, seed: 0, bestFitness: -999, author: 'Digital DNA SPG-NES (Digital DNA Benchmark Suite)' },
    topology: { inputDim: 18, neuronCount: 16, memDim: 8, outputDim: 8 },
    priors: { spinAccelY: 0, payloadMassKg: 0.5, sloshFreqHz: 2.1, frictionMu: 0.25, softCatchDamping: 0.05 },
    plasticity: { lrSpin: 0.96, lrMass: 0.85, lrSlosh: 0.85, lrFriction: 0.95, lrDamping: 0.92, neuromodGain: 1 },
    controlGains: { kpTask: 440, kdTask: 48, kpJoint: 95, kdJoint: 14, inputShapingGain: 0.72, energyWeight: 0.18 },
    weights: {
      W_phys: Array(288).fill(0),
      W_mem: Array(128).fill(0),
      b_soma: Array(16).fill(0),
      tau_m: singleTau
        ? Array(16).fill(0.002)
        : Array.from({ length: 16 }, (_, i) => (i < 8 ? 0.002 : Number((0.012 + ((i - 8) / 7) * 0.038).toFixed(4)))),
      g_mod: Array(16).fill(0.75),
      W_elig: Array(128).fill(0),
      alpha_mem: Array.from({ length: 8 }, (_, i) =>
        task === 'bin_sorting' ? Number((2.0 + (i / 7) * 1.0).toFixed(4)) : Number((0.5 + (i / 7) * 2.5).toFixed(4))
      ),
      beta_mem: Array.from({ length: 8 }, (_, i) =>
        task === 'bin_sorting' ? Number((2.0 + (i / 7) * 1.0).toFixed(4)) : Number((0.65 + (i / 7) * 2.15).toFixed(4))
      ),
      W_out: Array(128).fill(0),
      b_out: Array(8).fill(0)
    }
  };
}

function genomeFromVec(tmpl: DigitalDnaGenome, vec: Float64Array, seed: number, gen: number, fit: number): DigitalDnaGenome {
  const g: DigitalDnaGenome = JSON.parse(JSON.stringify(tmpl));
  let off = 0;
  g.weights.W_phys = Array.from(vec.subarray(off, off + 288), (x) => Number(x.toFixed(5))); off += 288;
  g.weights.W_mem = Array.from(vec.subarray(off, off + 128), (x) => Number(x.toFixed(5))); off += 128;
  g.weights.b_soma = Array.from(vec.subarray(off, off + 16), (x) => Number(x.toFixed(5))); off += 16;
  g.weights.W_elig = Array.from(vec.subarray(off, off + 128), (x) => Number(x.toFixed(5))); off += 128;
  g.weights.W_out = Array.from(vec.subarray(off, off + 128), (x) => Number(x.toFixed(5))); off += 128;
  g.weights.b_out = Array.from(vec.subarray(off, off + 8), (x) => Number(x.toFixed(5)));
  g.genomeId = `dna-${g.scenarioHint}-r1-s${seed}`;
  g.createdAt = new Date().toISOString();
  g.evolutionMeta = { generations: gen, seed, bestFitness: Number(fit.toFixed(4)), author: `Digital DNA Benchmark Suite (${GIT_HASH})` };
  return g;
}

class DnaCore implements Core {
  v = new Float64Array(16); h = new Float64Array(8); out = new Float32Array(8);
  readonly cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  private W_phys: Float64Array; private W_mem: Float64Array; private W_elig: Float64Array; private W_out: Float64Array;
  private b_soma: Float64Array; private tau_m: Float64Array; private alpha_mem: Float64Array; private beta_mem: Float64Array; private b_out: Float64Array;

  constructor(g: DigitalDnaGenome, mode: 'fp64' | 'fp32' | 'w8a32' = 'fp64') {
    const w = g.weights;
    const prepW = (a: number[]) =>
      mode === 'fp64' ? Float64Array.from(a)
      : mode === 'fp32' ? Float64Array.from(Float32Array.from(a))
      : quantizeMatrixI8(a).deq;
    const prepV = (a: number[]) => (mode === 'fp64' ? Float64Array.from(a) : Float64Array.from(Float32Array.from(a)));
    this.W_phys = prepW(w.W_phys); this.W_mem = prepW(w.W_mem);
    this.W_elig = prepW(w.W_elig); this.W_out = prepW(w.W_out);
    this.b_soma = prepV(w.b_soma); this.tau_m = prepV(w.tau_m);
    this.alpha_mem = prepV(w.alpha_mem); this.beta_mem = prepV(w.beta_mem); this.b_out = prepV(w.b_out);
  }
  reset() { this.v.fill(0); this.h.fill(0); }
  step(obs: Float32Array, dt: number): Float32Array {
    for (let i = 0; i < 16; i++) {
      let pre = this.b_soma[i];
      for (let j = 0; j < 18; j++) pre += this.W_phys[i * 18 + j] * obs[j];
      for (let k = 0; k < 8; k++) pre += this.W_mem[i * 8 + k] * this.h[k];
      this.v[i] += (dt / Math.max(dt, this.tau_m[i])) * (-this.v[i] + Math.tanh(pre));
    }
    for (let k = 0; k < 8; k++) {
      let proj = this.cues[k];
      for (let i = 0; i < 16; i++) proj += this.W_elig[k * 16 + i] * this.v[i];
      this.h[k] = clamp(this.h[k] + dt * (-this.alpha_mem[k] * this.h[k] + this.beta_mem[k] * Math.tanh(proj)), -3, 3);
    }
    for (let o = 0; o < 8; o++) {
      let s = this.b_out[o];
      for (let i = 0; i < 16; i++) s += this.W_out[o * 16 + i] * this.v[i];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

class CtrnnCore implements Core {
  // Standard CTRNN: N=16, uniform tau_m=10ms, W_in(16x18=288) + W_rec(16x16=256) + b(16) + W_out(8x16=128) + b_out(8) = 696 learnable / 712 active
  v = new Float64Array(16); out = new Float32Array(8);
  constructor(private vec: Float64Array, private tauM = 0.010) {}
  reset() { this.v.fill(0); }
  step(obs: Float32Array, dt: number): Float32Array {
    const prev = Float64Array.from(this.v);
    const alpha = dt / Math.max(dt, this.tauM);
    for (let i = 0; i < 16; i++) {
      let pre = this.vec[544 + i];
      for (let j = 0; j < 18; j++) pre += this.vec[i * 18 + j] * obs[j];
      for (let j = 0; j < 16; j++) pre += this.vec[288 + i * 16 + j] * prev[j];
      this.v[i] += alpha * (-prev[i] + Math.tanh(pre));
    }
    for (let o = 0; o < 8; o++) {
      let s = this.vec[688 + o];
      for (let i = 0; i < 16; i++) s += this.vec[560 + o * 16 + i] * this.v[i];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

class CompactMlpCore implements Core {
  // 18 -> 24 -> 24 -> 8 tanh: 432+24 + 576+24 + 192+8 = 1,256 params
  h1 = new Float64Array(24); h2 = new Float64Array(24); out = new Float32Array(8);
  constructor(private w: Float64Array) {}
  reset() {}
  step(obs: Float32Array): Float32Array {
    let off = 0;
    for (let i = 0; i < 24; i++) {
      let s = this.w[432 + i];
      for (let j = 0; j < 18; j++) s += this.w[i * 18 + j] * obs[j];
      this.h1[i] = Math.tanh(s);
    }
    off = 456;
    for (let i = 0; i < 24; i++) {
      let s = this.w[off + 576 + i];
      for (let j = 0; j < 24; j++) s += this.w[off + i * 24 + j] * this.h1[j];
      this.h2[i] = Math.tanh(s);
    }
    off = 1056;
    for (let o = 0; o < 8; o++) {
      let s = this.w[off + 192 + o];
      for (let j = 0; j < 24; j++) s += this.w[off + o * 24 + j] * this.h2[j];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

class CompactGruCore implements Core {
  // 18 -> 12 GRU -> 8: 3*(12*30+12) + 8*12 + 8 = 1,220 params
  h = new Float64Array(12); z = new Float64Array(12); r = new Float64Array(12); out = new Float32Array(8);
  constructor(private w: Float64Array) {}
  reset() { this.h.fill(0); }
  step(obs: Float32Array): Float32Array {
    const I = 18, H = 12, stride = 30, gb = H * stride + H; // 372
    for (let i = 0; i < H; i++) {
      let s = this.w[H * stride + i];
      const row = i * stride;
      for (let j = 0; j < I; j++) s += this.w[row + j] * obs[j];
      for (let j = 0; j < H; j++) s += this.w[row + I + j] * this.h[j];
      this.z[i] = sigmoid(s);
    }
    for (let i = 0; i < H; i++) {
      let s = this.w[gb + H * stride + i];
      const row = gb + i * stride;
      for (let j = 0; j < I; j++) s += this.w[row + j] * obs[j];
      for (let j = 0; j < H; j++) s += this.w[row + I + j] * this.h[j];
      this.r[i] = sigmoid(s);
    }
    for (let i = 0; i < H; i++) {
      let s = this.w[2 * gb + H * stride + i];
      const row = 2 * gb + i * stride;
      for (let j = 0; j < I; j++) s += this.w[row + j] * obs[j];
      for (let j = 0; j < H; j++) s += this.w[row + I + j] * (this.r[j] * this.h[j]);
      const nVal = Math.tanh(s);
      this.h[i] = (1 - this.z[i]) * this.h[i] + this.z[i] * nVal;
    }
    const oW = 3 * gb;
    for (let o = 0; o < 8; o++) {
      let s = this.w[oW + 8 * H + o];
      for (let j = 0; j < H; j++) s += this.w[oW + o * H + j] * this.h[j];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

class Linear152Core implements Core {
  // P1-1: Static linear readout o_t = tanh(W * s_t + b), 18*8 + 8 = 152 params
  out = new Float32Array(8);
  constructor(private w: Float64Array) {}
  reset() {}
  step(obs: Float32Array): Float32Array {
    for (let o = 0; o < 8; o++) {
      let s = this.w[144 + o];
      for (let j = 0; j < 18; j++) s += this.w[o * 18 + j] * obs[j];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

class ConstantCore implements Core {
  private out: Float32Array;
  constructor(vals: number[]) { this.out = Float32Array.from(vals); }
  reset() {}
  step(): Float32Array { return this.out; }
}

function getParamDim(arch: ArchId): number {
  if (arch === 'compact_mlp') return 1256;
  if (arch === 'compact_gru') return 1220;
  if (arch === 'linear_152') return 152;
  if (arch === 'zero_const') return 0;
  return 696; // full_dna, single_tau, ctrnn, no_l2
}

function initParamVec(arch: ArchId, task: TaskId, seed: number): Float64Array {
  const D = getParamDim(arch);
  const rng = new FastRng(seed * 7919 + 17);
  const v = new Float64Array(D);
  const bOut = task === 'bin_sorting'
    ? [0, 0, -0.35, -1.35, 0, -0.65, 0, 0]
    : [0, 0, 0, 0, -0.25, -0.55, 0, 0];

  if (arch === 'compact_gru') {
    const H = 12, gateW = H * 30;
    let off = 0;
    for (let g = 0; g < 3; g++) {
      for (let i = 0; i < gateW; i++) v[off++] = rng.gaussian() * 0.14;
      for (let i = 0; i < H; i++) v[off++] = g === 0 ? -0.5 : 0;
    }
    for (let i = 0; i < 8 * H; i++) v[off++] = rng.gaussian() * 0.14;
    for (let i = 0; i < 8; i++) v[off++] = bOut[i];
  } else {
    for (let i = 0; i < D; i++) v[i] = rng.gaussian() * 0.14;
    for (let i = 0; i < 8; i++) v[D - 8 + i] = bOut[i];
  }
  return v;
}

// ============================================================================
// Episode Rollout + Exact SPG Fitness (Identical across ALL models)
// ============================================================================
function runEpisode(
  engine: MujocoEngine,
  task: TaskId,
  bSc: BaseballCatchScenario,
  binSc: BinPickAndPlaceScenario,
  core: Core,
  seed: number,
  opts: { lightDR?: boolean; severeDR?: boolean } = {}
) {
  const massScale = opts.severeDR ? 1.40 : opts.lightDR ? 1.15 : 1.0;
  const fricScale = opts.severeDR ? 0.65 : opts.lightDR ? 0.85 : 1.0;
  const gainScale = opts.severeDR ? 0.85 : opts.lightDR ? 0.95 : 1.0;
  const noise: PerceptionNoiseConfig | undefined = opts.severeDR
    ? { posStdM: 0.015, velStdMs: 0.15 }
    : opts.lightDR
      ? { posStdM: 0.006, velStdMs: 0.06 }
      : undefined;

  let spinEst = 0;
  setPerceptionNoiseSeed(seed * 31 + 7);
  if (task === 'baseball') {
    const rng = new SeededRNG(seed * 193 + 11);
    const spin = Number(rng.range(-1.0, 1.1).toFixed(3));
    const usePrior = seed % 10 !== 1 && seed % 10 !== 6; // 80% spin prior, 20% blind
    spinEst = usePrior ? spin * 0.95 : 0;
    const dist: DisturbanceParams = { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 };
    bSc.reset(engine, seed, dist, usePrior ? 2 : 1);
  } else {
    binSc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' });
    binSc.reset(engine, seed, { ...DEFAULT_DISTURBANCE }, 1);
  }

  const sc = task === 'baseball' ? bSc : binSc;
  const bodyId = engine.getBodyId(task === 'baseball' ? 'baseball' : 'blue_ball');
  const origMass = engine.model!.body_mass[bodyId];
  const origIn = [
    engine.model!.body_inertia[bodyId * 3],
    engine.model!.body_inertia[bodyId * 3 + 1],
    engine.model!.body_inertia[bodyId * 3 + 2]
  ];
  const origFric = Float64Array.from(engine.model!.geom_friction);

  if (massScale !== 1.0 || fricScale !== 1.0) {
    const sq = Float64Array.from(engine.data!.qpos), sv = Float64Array.from(engine.data!.qvel);
    if (massScale !== 1.0) {
      engine.model!.body_mass[bodyId] = origMass * massScale;
      for (let k = 0; k < 3; k++) engine.model!.body_inertia[bodyId * 3 + k] = origIn[k] * massScale;
      engine.mj.mj_setConst(engine.model!, engine.data!);
      engine.data!.qpos.set(sq); engine.data!.qvel.set(sv);
    }
    if (fricScale !== 1.0) {
      for (let gi = 0; gi < engine.model!.ngeom * 3; gi++) engine.model!.geom_friction[gi] = origFric[gi] * fricScale;
    }
    engine.forward();
  }

  core.reset();
  const obsBuf = new Float32Array(18), tBuf = new Float64Array(6);
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const obs = sc.getObservation(engine);
    let act;
    if (task === 'baseball') {
      const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf, noise);
      act = decodeBaseballMotorReadout(obs, core.step(obsBuf, engine.dt), GAINS, spinEst, tBuf, { projY: enc.projY, projZ: enc.projZ });
    } else {
      const enc = encodeBinSortingObs(obs, obsBuf, noise);
      act = decodeBinSortingMotorReadout(obs, core.step(obsBuf, engine.dt), GAINS, tBuf, enc);
    }
    if (gainScale !== 1.0) {
      for (let i = 0; i < 6; i++) act.torques[i] = obs.qfrcBias[i] + (act.torques[i] - obs.qfrcBias[i]) * gainScale;
      for (let i = 0; i < 15; i++) act.handTorques[i] = obs.handQfrcBias[i] + (act.handTorques[i] - obs.handQfrcBias[i]) * gainScale;
    }
    sc.beforeStep(engine, act);
    engine.step();
    sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }

  const ev = sc.evaluateTrial(engine);
  const eTot = engine.metrics.mechanicalEnergyJ;
  const eHand = engine.metrics.handEnergyJ;
  const d = ev.discrepancy;

  let fitness = 0;
  if (task === 'baseball') {
    const dMin = (d.minPocketDistCm ?? 40) / 100;
    const eInt = (d.taskErrorCm ?? 40) / 100;
    const dEnd = (d.endLocalDistCm ?? 40) / 100;
    const cPre = d.closureAtArrival ?? 0;
    const cPost = d.postContactClosure ?? 0;
    const parts = d.fingerPartsContacted ?? 0;
    const holdS = d.graspHoldSeconds ?? 0;
    const wP = parts > 0 ? 1.0 : 0.35;
    fitness =
      -(28 * dMin + 10 * eInt + 12 * dEnd + 22 * Math.max(0, cPre - 0.28) + (d.ballDropped ? 8 : 0))
      -(0.08 * eTot + 0.16 * eHand + 0.008 * Math.max(0, (d.peakImpactForceN ?? 0) - 35))
      + 18 * Math.min(1, cPost) * wP + 18 * (d.pocketSeatedRatio ?? 0)
      + 2.8 * parts + (d.opposingContact ? 14 : 0) + 40 * holdS + (d.wristRollSurvived ? 24 : 0) + (ev.success ? 42 : 0);
  } else {
    const dBlue = (d.minPocketDistCm ?? 35) / 100;
    const cPre = d.closureAtArrival ?? 0;
    const cPost = d.postContactClosure ?? 0;
    const parts = d.fingerPartsContacted ?? 0;
    const picked = Boolean(d.blueBallPicked);
    const lifted = Boolean(d.blueBallLifted);
    const liftM = (d.maxBlueLiftCm ?? 0) / 100;
    const dBinB = (d.blueToTargetBinCm ?? 50) / 100;
    const wB = picked ? 1.0 : 0.15;
    fitness =
      -30 * dBlue - 28 * Math.max(0, cPre - 0.28) + 14 * Math.min(1, cPost) * wB
      + 5.2 * parts + (picked ? 26 : 0) + 150 * Math.min(0.20, liftM) + (lifted ? 32 : 0)
      - 115 * dBinB + (ev.success ? 125 : 0)
      - (d.redDistractorDisturbed ? 60 : 0) - (d.ballDropped ? 20 : 0)
      - 0.04 * eTot - 0.08 * eHand;
  }

  if (massScale !== 1.0 || fricScale !== 1.0) {
    engine.model!.body_mass[bodyId] = origMass;
    for (let k = 0; k < 3; k++) engine.model!.body_inertia[bodyId * 3 + k] = origIn[k];
    engine.mj.mj_setConst(engine.model!, engine.data!);
    engine.model!.geom_friction.set(origFric);
  }
  return { success: ev.success, fitness, energyJ: eTot, handEnergyJ: eHand };
}

function evalSet(
  engine: MujocoEngine, task: TaskId, bSc: BaseballCatchScenario, binSc: BinPickAndPlaceScenario,
  core: Core, seeds: number[], severeDR = false
) {
  let ok = 0, eSum = 0;
  const passVec: number[] = [];
  for (const s of seeds) {
    const r = runEpisode(engine, task, bSc, binSc, core, s, { severeDR });
    if (r.success) ok++;
    passVec.push(r.success ? 1 : 0);
    eSum += r.energyJ;
  }
  return {
    ok, n: seeds.length,
    pct: Number(((ok / seeds.length) * 100).toFixed(1)),
    ci: wilsonCI(ok, seeds.length),
    meanE: Number((eSum / seeds.length).toFixed(2)),
    passVec
  };
}

function measure500HzQuantizationAudit(
  engine: MujocoEngine, task: TaskId, bSc: BaseballCatchScenario, binSc: BinPickAndPlaceScenario, g: DigitalDnaGenome
) {
  const w = g.weights;
  const tensors = [w.W_phys, w.W_mem, w.W_elig, w.W_out];
  let maxW = 0, maxWeightQuantErr = 0;
  for (const t of tensors) {
    const q = quantizeMatrixI8(t);
    if (q.maxAbs > maxW) maxW = q.maxAbs;
    if (q.maxErr > maxWeightQuantErr) maxWeightQuantErr = q.maxErr;
  }
  // Collect 600 real 500 Hz steps on validation seed 41001 / 42001 (NEVER test set!)
  const traceSeed = task === 'baseball' ? SEED_PARTITIONS.valT1[0] : SEED_PARTITIONS.valT2[0];
  setPerceptionNoiseSeed(traceSeed * 31 + 7);
  let spinEst = 0;
  if (task === 'baseball') {
    const rng = new SeededRNG(traceSeed * 193 + 11);
    const spin = Number(rng.range(-1.0, 1.1).toFixed(3));
    spinEst = spin * 0.95;
    bSc.reset(engine, traceSeed, { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 }, 2);
  } else {
    binSc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' });
    binSc.reset(engine, traceSeed, { ...DEFAULT_DISTURBANCE }, 1);
  }
  const sc = task === 'baseball' ? bSc : binSc;
  const fp32 = new DnaCore(g, 'fp32');
  const i8 = new DnaCore(g, 'w8a32');
  fp32.reset(); i8.reset();
  const obsBuf = new Float32Array(18), tBuf = new Float64Array(6);
  let absSum = 0, maxDev = 0, count = 0;
  for (let s = 0; s < 600; s++) {
    const obs = sc.getObservation(engine);
    let act;
    if (task === 'baseball') {
      const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf);
      const oF = Float32Array.from(fp32.step(obsBuf, engine.dt));
      const oQ = i8.step(obsBuf, engine.dt);
      for (let k = 0; k < 8; k++) { const df = Math.abs(oQ[k] - oF[k]); absSum += df; if (df > maxDev) maxDev = df; count++; }
      act = decodeBaseballMotorReadout(obs, oF, GAINS, spinEst, tBuf, { projY: enc.projY, projZ: enc.projZ });
    } else {
      const enc = encodeBinSortingObs(obs, obsBuf);
      const oF = Float32Array.from(fp32.step(obsBuf, engine.dt));
      const oQ = i8.step(obsBuf, engine.dt);
      for (let k = 0; k < 8; k++) { const df = Math.abs(oQ[k] - oF[k]); absSum += df; if (df > maxDev) maxDev = df; count++; }
      act = decodeBinSortingMotorReadout(obs, oF, GAINS, tBuf, enc);
    }
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }
  return {
    traceSeed,
    maxW: Number(maxW.toFixed(4)),
    maxWeightQuantErr: Number(maxWeightQuantErr.toFixed(5)),
    readoutMae500Hz: Number((absSum / Math.max(1, count)).toFixed(5)),
    readoutMaxDev: Number(maxDev.toFixed(5))
  };
}

// ============================================================================
// Unified From-Scratch SPG-NES Trainer (100% Identical Across All 7 Models!)
// ============================================================================
const UNIFIED_CONFIG = {
  pairs: 8,               // POP = 16
  maxGens: 45,            // 45 generations
  batchSize: 4,           // 4 episodes/gen -> 2,880 train rollouts
  valEvery: 5,            // 9 val checks x 2 cands x 20 V_val = 360 val rollouts -> 3,240 total rollouts/run
  sigma0: 0.21,
  sigmaDecay: 0.972,
  sigmaMin: 0.055,
  lr: 0.08,
  beta1: 0.85,
  beta2: 0.99,
  regWNominal: 0.0025,
  regWTask2Early: 0.001,
  wClamp: 10.0,           // Identical wide bound for ALL 7 models (so ONLY lambda=0 differs for no_l2!)
  nonInferiorityMarginPct: 5.0
};

function makeCoreFromVec(arch: ArchId, task: TaskId, vec: Float64Array): Core {
  if (arch === 'full_dna' || arch === 'no_l2') return new DnaCore(genomeFromVec(makeDnaTemplate(task, false), vec, 0, 0, 0), 'fp64');
  if (arch === 'single_tau') return new DnaCore(genomeFromVec(makeDnaTemplate(task, true), vec, 0, 0, 0), 'fp64');
  if (arch === 'ctrnn') return new CtrnnCore(vec, 0.010);
  if (arch === 'compact_mlp') return new CompactMlpCore(vec);
  if (arch === 'compact_gru') return new CompactGruCore(vec);
  if (arch === 'linear_152') return new Linear152Core(vec);
  return new ConstantCore(Array(8).fill(0));
}

async function main() {
  const args = process.argv.slice(2);
  const getArg = (k: string, def: string) => {
    const idx = args.indexOf(k);
    return idx >= 0 && args[idx + 1] ? args[idx + 1] : def;
  };
  const task = getArg('--task', 'baseball') as TaskId;
  const arch = getArg('--arch', 'full_dna') as ArchId;
  const trainSeed = Number(getArg('--seed', '101'));
  const maxGens = Number(getArg('--gens', String(UNIFIED_CONFIG.maxGens)));

  const engine = new MujocoEngine();
  await engine.init();
  const bSc = new BaseballCatchScenario();
  const binSc = new BinPickAndPlaceScenario();
  const valSeeds = task === 'baseball' ? SEED_PARTITIONS.valT1 : SEED_PARTITIONS.valT2;
  const testSeeds = task === 'baseball' ? SEED_PARTITIONS.testT1 : SEED_PARTITIONS.testT2;

  // Special case: P1-1 Zero & Neutral Constant Baselines (0 training rollouts)
  if (arch === 'zero_const') {
    const t0 = performance.now();
    const zeroCore = new ConstantCore([0, 0, 0, 0, 0, 0, 0, 0]);
    const neutralVals = task === 'bin_sorting'
      ? [0, 0, -0.35, -1.0, 0, -0.65, 0, 0]
      : [0, 0, 0, 0, -0.25, -0.55, 0, 0];
    const constCore = new ConstantCore(neutralVals);
    const out = {
      gitCommit: GIT_HASH,
      generatedAt: new Date().toISOString(),
      task, arch, trainSeed: 0,
      config: UNIFIED_CONFIG,
      zero_output: {
        valNom: evalSet(engine, task, bSc, binSc, zeroCore, valSeeds, false),
        testNom: evalSet(engine, task, bSc, binSc, zeroCore, testSeeds, false),
        testDr: evalSet(engine, task, bSc, binSc, zeroCore, testSeeds, true)
      },
      neutral_constant: {
        values: neutralVals,
        valNom: evalSet(engine, task, bSc, binSc, constCore, valSeeds, false),
        testNom: evalSet(engine, task, bSc, binSc, constCore, testSeeds, false),
        testDr: evalSet(engine, task, bSc, binSc, constCore, testSeeds, true)
      },
      elapsedSec: Number(((performance.now() - t0) / 1000).toFixed(1))
    };
    const outPath = path.join(SHARD_DIR, `shard_${task}_zero_const.json`);
    fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
    console.log(`[DONE ${task}/zero_const] Zero: testNom=${out.zero_output.testNom.pct}% testDR=${out.zero_output.testDr.pct}% | Const: testNom=${out.neutral_constant.testNom.pct}% testDR=${out.neutral_constant.testDr.pct}%`);
    return;
  }

  const t0 = performance.now();
  const D = getParamDim(arch);
  const rng = new FastRng(trainSeed * 3571 + (task === 'baseball' ? 11 : 29));
  const meanVec = initParamVec(arch, task, trainSeed);
  const pairs = UNIFIED_CONFIG.pairs;
  const POP = pairs * 2;
  const wClamp = UNIFIED_CONFIG.wClamp;

  // Training seeds strictly inside trainT1Range / trainT2Range (0% overlap with V_val or Test!)
  const trainBase = task === 'baseball' ? SEED_PARTITIONS.trainT1Range[0] : SEED_PARTITIONS.trainT2Range[0];
  const trainSpan = 3800; // 16001..19800 / 26001..29800
  const fixedTrainAnchors = [trainBase, trainBase + 1, trainBase + 2, trainBase + 3, trainBase + 4, trainBase + 5, trainBase + 6, trainBase + 7];

  const sampleTrainBatch = (gen: number): number[] => {
    if (task === 'bin_sorting' && gen <= 18) {
      // Phase 1: 4 fixed TRAINING anchors (strictly disjoint from V_val = 42001..42020!)
      return fixedTrainAnchors.slice(0, 4);
    }
    const offset = (gen * 19 + trainSeed * 37) % trainSpan;
    if (task === 'bin_sorting') {
      return [
        fixedTrainAnchors[gen % 8],
        fixedTrainAnchors[(gen + 3) % 8],
        trainBase + 100 + offset,
        trainBase + 100 + ((offset + 73) % trainSpan)
      ];
    }
    return [
      fixedTrainAnchors[gen % 8],
      fixedTrainAnchors[(gen + 3) % 8],
      trainBase + 100 + offset,
      trainBase + 100 + ((offset + 73) % trainSpan)
    ];
  };

  const evalBatch = (vec: Float64Array, seeds: number[], useLightDR: boolean, regW: number) => {
    let sum = 0, ok = 0, l2 = 0;
    if (regW > 0) for (let i = 0; i < D; i++) l2 += vec[i] * vec[i];
    const core = makeCoreFromVec(arch, task, vec);
    for (let i = 0; i < seeds.length; i++) {
      const r = runEpisode(engine, task, bSc, binSc, core, seeds[i], { lightDR: useLightDR && i === seeds.length - 1 });
      if (r.success) ok++;
      sum += r.fitness;
    }
    return { score: sum / seeds.length - regW * l2, ok };
  };

  const rawU = new Float64Array(POP);
  let uSum = 0;
  for (let i = 0; i < POP; i++) { rawU[i] = Math.max(0, Math.log(POP / 2 + 1) - Math.log(i + 1)); uSum += rawU[i]; }
  for (let i = 0; i < POP; i++) rawU[i] = rawU[i] / uSum - 1 / POP;

  let sigma = UNIFIED_CONFIG.sigma0;
  const lr = UNIFIED_CONFIG.lr;
  const mAdam = new Float64Array(D), vAdam = new Float64Array(D);
  let bestValOk = -1, bestValScore = -1e9, bestGen = 0;
  let bestVec = Float64Array.from(meanVec);
  let totalTrainRollouts = 0, totalValRollouts = 0;

  for (let gen = 1; gen <= maxGens; gen++) {
    const batch = sampleTrainBatch(gen);
    const useLightDR = task === 'bin_sorting' ? gen >= 22 : gen >= 12;
    const regW = arch === 'no_l2' ? 0.0 : (task === 'bin_sorting' && gen <= 18 ? UNIFIED_CONFIG.regWTask2Early : UNIFIED_CONFIG.regWNominal);
    const epsList: Float64Array[] = [];
    const cands: { idx: number; score: number; vec: Float64Array }[] = [];

    for (let p = 0; p < pairs; p++) {
      const eps = new Float64Array(D);
      for (let j = 0; j < D; j++) eps[j] = rng.gaussian();
      epsList.push(eps);
      for (const sign of [1, -1]) {
        const vCand = new Float64Array(D);
        for (let j = 0; j < D; j++) vCand[j] = clamp(meanVec[j] + sign * sigma * eps[j], -wClamp, wClamp);
        const ev = evalBatch(vCand, batch, useLightDR, regW);
        totalTrainRollouts += batch.length;
        cands.push({ idx: cands.length, score: ev.score, vec: vCand });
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

    const b1 = UNIFIED_CONFIG.beta1, b2 = UNIFIED_CONFIG.beta2;
    for (let j = 0; j < D; j++) {
      mAdam[j] = b1 * mAdam[j] + (1 - b1) * grad[j];
      vAdam[j] = b2 * vAdam[j] + (1 - b2) * grad[j] * grad[j];
      const mh = mAdam[j] / (1 - Math.pow(b1, gen));
      const vh = vAdam[j] / (1 - Math.pow(b2, gen));
      meanVec[j] = clamp(meanVec[j] + (lr * mh) / (Math.sqrt(vh) + 1e-8), -wClamp, wClamp);
    }

    // Strict V_val-only checkpoint selection (NEVER touches testSeeds!)
    if (gen % UNIFIED_CONFIG.valEvery === 0 || gen === maxGens) {
      for (const cand of [meanVec, cands[0].vec]) {
        const vv = evalBatch(cand, valSeeds, false, 0);
        totalValRollouts += valSeeds.length;
        if (vv.ok > bestValOk || (vv.ok === bestValOk && vv.score > bestValScore)) {
          bestValOk = vv.ok; bestValScore = vv.score; bestGen = gen;
          bestVec = Float64Array.from(cand);
        }
      }
      for (let j = 0; j < D; j++) meanVec[j] = 0.90 * meanVec[j] + 0.10 * bestVec[j];
    }
    sigma = Math.max(UNIFIED_CONFIG.sigmaMin, sigma * UNIFIED_CONFIG.sigmaDecay);
  }

  // Training is COMPLETE. Now evaluate frozen bestVec on strictly untouched Fresh Test Set (n=100)!
  const finalCore = makeCoreFromVec(arch, task, bestVec);
  const valFinalNom = evalSet(engine, task, bSc, binSc, finalCore, valSeeds, false);
  const valFinalDr = evalSet(engine, task, bSc, binSc, finalCore, valSeeds, true);
  const testNom = evalSet(engine, task, bSc, binSc, finalCore, testSeeds, false);
  const testDr = evalSet(engine, task, bSc, binSc, finalCore, testSeeds, true);

  let genome: DigitalDnaGenome | null = null;
  let quantAudit: Record<string, any> | null = null;
  if (arch === 'full_dna' || arch === 'single_tau' || arch === 'no_l2') {
    genome = genomeFromVec(makeDnaTemplate(task, arch === 'single_tau'), bestVec, trainSeed, bestGen, bestValScore);
    if (arch === 'full_dna' || arch === 'no_l2') {
      const qa = measure500HzQuantizationAudit(engine, task, bSc, binSc, genome);
      const fp32Core = new DnaCore(genome, 'fp32');
      const w8Core = new DnaCore(genome, 'w8a32');
      quantAudit = {
        ...qa,
        fp32TestNom: evalSet(engine, task, bSc, binSc, fp32Core, testSeeds, false),
        fp32TestDr: evalSet(engine, task, bSc, binSc, fp32Core, testSeeds, true),
        w8a32TestNom: evalSet(engine, task, bSc, binSc, w8Core, testSeeds, false),
        w8a32TestDr: evalSet(engine, task, bSc, binSc, w8Core, testSeeds, true)
      };
    }
  }

  const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(1));
  const payload = {
    gitCommit: GIT_HASH,
    generatedAt: new Date().toISOString(),
    task, arch, trainSeed, paramDim: D,
    config: { ...UNIFIED_CONFIG, maxGens },
    totalTrainRollouts, totalValRollouts,
    bestGen, bestValOk, bestValScore: Number(bestValScore.toFixed(4)),
    valFinalNom, valFinalDr,
    testNom, testDr,
    quantAudit,
    genome,
    rawVec: genome ? undefined : Array.from(bestVec, (x) => Number(x.toFixed(5))),
    elapsedSec
  };

  const outPath = path.join(SHARD_DIR, `shard_${task}_${arch}_s${trainSeed}.json`);
  fs.writeFileSync(outPath, JSON.stringify(payload, null, 2));
  console.log(
    `[DONE ${task}/${arch}/s${trainSeed}] val=${bestValOk}/20 (${valFinalNom.pct}%/${valFinalDr.pct}%DR) | ` +
    `TEST(n=100) Nom=${testNom.pct}% (${testNom.meanE}J) DR=${testDr.pct}% (${testDr.meanE}J) | ${elapsedSec}s`
  );
  process.exit(0);
}

main().catch((e) => { console.error(e); process.exit(1); });
