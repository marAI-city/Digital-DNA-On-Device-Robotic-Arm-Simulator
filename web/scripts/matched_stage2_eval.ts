/**
 * Matched Stage-2 Strictly Separated Fresh Held-Out Evaluation Suite (PROTOCOL.md Sections 3.2 & 4)
 *
 * Strictly executes ONLY after all 60 Stage-2 checkpoints are frozen under
 * presets/training_checkpoints/matched_stage2/checkpoints/.
 *
 * Modes:
 *   --mode=compact500 --task=baseball|bin_sorting --arch=... --seed=...
 *       Evaluates 1 frozen Stage-2 checkpoint on fresh untouched n=500 seeds (70001..70500 / 80001..80500)
 *       under Nominal & Severe DR (+ W8A32 INT8 for DNA variants & Linear-152).
 *   --mode=heavy500 --task=baseball|bin_sorting
 *       Evaluates all heavy baselines (MLP-256, LSTM-128, ACT 0ms/4ms, Diffusion 0ms/14ms) + Tuned FSM
 *       + Zero/Constant on the exact same fresh n=500 seeds (uses GPU server when available for identical
 *       deterministic outputs with exact CPU-1T delay ticks).
 *   --mode=stress --arch=linear_152|compact_mlp|full_dna|single_tau|heavy_ref
 *       Evaluates V_val-selected Stage-2 architecture across:
 *         (1) Realistic physics sensitivity (fresh n=200: 70001..70200 / 80001..80200),
 *         (2) Dual control-loop latency (FIFO & Direct ZOH, fresh n=200),
 *         (3) Task 1 5-tier OOD dynamic stress (55001..55500, n=100/tier),
 *         (4) Task 2 dense clutter scaling (K=2..10, 65001..65100 single-shot n=100, 65001..65050 Retry-Only n=50).
 *   --mode=dropout
 *       Compact partial-observability boundary test (n=500 fresh seeds/task):
 *       Zero-shot intermittent visual frame dropout (20% and 40% burst packet loss holding stale
 *       camera object state across 20-40 ms [10-20 ticks], plus 40% 60-100 ms occlusion, while
 *       500 Hz proprioception and 6-part tactile updates continue) comparing V_val-selected Stage-2
 *       Static Linear-152, Compact MLP, Single-tau DNA, Full Dual-Timescale DNA, Matched CTRNN,
 *       Heavy MLP-256, and Heavy LSTM-128.
 */
import fs from 'node:fs';
import path from 'node:path';
import { execSync, spawn } from 'node:child_process';
import readline from 'node:readline';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { buildScenarioMjcf } from '../src/physics/mjcfBuilder';
import { BaseballCatchScenario } from '../src/scenarios/baseballCatch';
import { BinPickAndPlaceScenario } from '../src/scenarios/binPickAndPlace';
import {
  encodeBaseballSpatioPhysicalObs, decodeBaseballMotorReadout,
  encodeBinSortingObs, decodeBinSortingMotorReadout,
  setPerceptionNoiseSeed, type PerceptionNoiseConfig
} from '../src/models/digitalDnaAgent';
import { DEFAULT_DISTURBANCE } from '../src/scenarios/baseScenario';
import { SeededRNG } from '../src/utils/prng';
import type { AgentObservation, DigitalDnaGenome } from '../src/types';

type TaskId = 'baseball' | 'bin_sorting';
type CompactArchId = 'linear_152' | 'compact_mlp' | 'full_dna' | 'single_tau' | 'no_l2' | 'ctrnn';

const ROOT = path.resolve(process.cwd(), '..');
const BENCH_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'benchmark_suite');
const MODEL_DIR = path.join(BENCH_DIR, 'heavy_models');
const S2_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'matched_stage2');
const CKPT_DIR = path.join(S2_DIR, 'checkpoints');
const EVAL_SHARD_DIR = path.join(S2_DIR, 'eval_shards');
fs.mkdirSync(EVAL_SHARD_DIR, { recursive: true });

const PY_EXE = process.env.PYTHON_BIN || 'python';
const SERVER_PY = process.env.HEAVY_SERVER_PY || path.join(ROOT, 'web', 'scripts', 'bench_heavy_server.py');

let GIT_HASH = 'unknown';
try { GIT_HASH = execSync('git rev-parse --short HEAD', { cwd: ROOT, encoding: 'utf-8' }).trim(); } catch {}

const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_B: [number, number, number] = [0.56, +0.24, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const isIn = (p: [number, number, number], c: [number, number, number], h: number) =>
  Math.abs(p[0] - c[0]) <= h && Math.abs(p[1] - c[1]) <= h && p[2] >= c[2] + 0.01 && p[2] <= c[2] + 0.14;

// ============================================================================
// Runtime Disjoint Seed Partition Verification
// ============================================================================
const SEED_PARTITIONS = {
  trainT1Range: [16001, 19999] as const,
  trainT2Range: [26001, 29999] as const,
  valT1: Array.from({ length: 20 }, (_, i) => 41001 + i),
  valT2: Array.from({ length: 20 }, (_, i) => 42001 + i),
  demoT1Range: [31001, 31999] as const,
  demoT2Range: [32001, 32999] as const,
  demoClearRange: [33001, 33999] as const,
  test100T1: Array.from({ length: 100 }, (_, i) => 50001 + i),
  test100T2: Array.from({ length: 100 }, (_, i) => 60001 + i),
  freshTest500T1: Array.from({ length: 500 }, (_, i) => 70001 + i),
  freshTest500T2: Array.from({ length: 500 }, (_, i) => 80001 + i),
  stressT1Range: [55001, 55500] as const,
  clutterT2Range: [65001, 65100] as const,
};
(function assertDisjoint() {
  const exp = (r: readonly [number, number]) => Array.from({ length: r[1] - r[0] + 1 }, (_, i) => r[0] + i);
  const buckets: [string, number[]][] = [
    ['trainT1', exp(SEED_PARTITIONS.trainT1Range)], ['trainT2', exp(SEED_PARTITIONS.trainT2Range)],
    ['valT1', SEED_PARTITIONS.valT1], ['valT2', SEED_PARTITIONS.valT2],
    ['demoT1', exp(SEED_PARTITIONS.demoT1Range)], ['demoT2', exp(SEED_PARTITIONS.demoT2Range)],
    ['demoClear', exp(SEED_PARTITIONS.demoClearRange)],
    ['test100T1', SEED_PARTITIONS.test100T1], ['test100T2', SEED_PARTITIONS.test100T2],
    ['freshTest500T1', SEED_PARTITIONS.freshTest500T1], ['freshTest500T2', SEED_PARTITIONS.freshTest500T2],
    ['stressT1', exp(SEED_PARTITIONS.stressT1Range)], ['clutterT2', exp(SEED_PARTITIONS.clutterT2Range)],
  ];
  const seen = new Map<number, string>();
  for (const [nm, arr] of buckets) {
    for (const s of arr) {
      const prev = seen.get(s);
      if (prev && prev !== nm) throw new Error(`SEED PARTITION VIOLATION: ${s} in ${prev} & ${nm}`);
      seen.set(s, nm);
    }
  }
})();

const FRESH_T1_500 = SEED_PARTITIONS.freshTest500T1;
const FRESH_T2_500 = SEED_PARTITIONS.freshTest500T2;
const FRESH_T1_200 = FRESH_T1_500.slice(0, 200);
const FRESH_T2_200 = FRESH_T2_500.slice(0, 200);
const CLUTTER_100 = Array.from({ length: 100 }, (_, i) => 65001 + i);
const CLUTTER_50 = Array.from({ length: 50 }, (_, i) => 65001 + i);

function wilsonCI(k: number, n: number): [number, number] {
  const z = 1.959963984540054, p = k / n, d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Number((Math.max(0, c - h) * 100).toFixed(2)), Number((Math.min(1, c + h) * 100).toFixed(2))];
}

function quantizeMatrixI8(arr: number[]) {
  let maxAbs = 1e-8;
  for (const v of arr) if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  const scale = Math.fround(maxAbs / 127.0);
  const deq = new Float64Array(arr.length);
  for (let i = 0; i < arr.length; i++) deq[i] = Math.fround(clamp(Math.round(arr[i] / scale), -127, 127) * scale);
  return deq;
}

interface Policy { reset(): void; step(obs: Float32Array, dt: number): Promise<Float32Array> | Float32Array; }

class DnaCore implements Policy {
  v = new Float64Array(16); h = new Float64Array(8); out = new Float32Array(8);
  readonly cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  private W_phys: Float64Array; private W_mem: Float64Array; private W_elig: Float64Array; private W_out: Float64Array;
  private b_soma: Float64Array; private tau_m: Float64Array; private alpha_mem: Float64Array; private beta_mem: Float64Array; private b_out: Float64Array;
  constructor(g: DigitalDnaGenome, mode: 'fp64' | 'w8a32' = 'fp64') {
    const w = g.weights;
    const pw = (a: number[]) => mode === 'fp64' ? Float64Array.from(a) : quantizeMatrixI8(a);
    const pv = (a: number[]) => mode === 'fp64' ? Float64Array.from(a) : Float64Array.from(Float32Array.from(a));
    this.W_phys = pw(w.W_phys); this.W_mem = pw(w.W_mem); this.W_elig = pw(w.W_elig); this.W_out = pw(w.W_out);
    this.b_soma = pv(w.b_soma); this.tau_m = pv(w.tau_m); this.alpha_mem = pv(w.alpha_mem); this.beta_mem = pv(w.beta_mem); this.b_out = pv(w.b_out);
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

class CtrnnCore implements Policy {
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

class CompactMlpCore implements Policy {
  h1 = new Float64Array(24); h2 = new Float64Array(24); out = new Float32Array(8);
  constructor(private w: Float64Array) {}
  reset() {}
  step(obs: Float32Array): Float32Array {
    for (let i = 0; i < 24; i++) {
      let s = this.w[432 + i];
      for (let j = 0; j < 18; j++) s += this.w[i * 18 + j] * obs[j];
      this.h1[i] = Math.tanh(s);
    }
    for (let i = 0; i < 24; i++) {
      let s = this.w[456 + 576 + i];
      for (let j = 0; j < 24; j++) s += this.w[456 + i * 24 + j] * this.h1[j];
      this.h2[i] = Math.tanh(s);
    }
    for (let o = 0; o < 8; o++) {
      let s = this.w[1056 + 192 + o];
      for (let j = 0; j < 24; j++) s += this.w[1056 + o * 24 + j] * this.h2[j];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

class Linear152Core implements Policy {
  out = new Float32Array(8);
  private W: Float64Array; private b: Float64Array;
  constructor(raw: number[], mode: 'fp64' | 'w8a32' = 'fp64') {
    const wArr = raw.slice(0, 144);
    const bArr = raw.slice(144, 152);
    this.W = mode === 'fp64' ? Float64Array.from(wArr) : quantizeMatrixI8(wArr);
    this.b = mode === 'fp64' ? Float64Array.from(bArr) : Float64Array.from(Float32Array.from(bArr));
  }
  reset() {}
  step(obs: Float32Array): Float32Array {
    for (let o = 0; o < 8; o++) {
      let s = this.b[o];
      for (let j = 0; j < 18; j++) s += this.W[o * 18 + j] * obs[j];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

class ConstantCore implements Policy {
  private out: Float32Array;
  constructor(vals: number[]) { this.out = Float32Array.from(vals); }
  reset() {}
  step(): Float32Array { return this.out; }
}

class HeavyMlp256 implements Policy {
  private W0: Float32Array; private b0: Float32Array; private W1: Float32Array; private b1: Float32Array;
  private W2: Float32Array; private b2: Float32Array;
  private h0 = new Float32Array(256); private h1 = new Float32Array(256); private out = new Float32Array(8);
  constructor(p: string) {
    const sd = JSON.parse(fs.readFileSync(p, 'utf-8'));
    this.W0 = Float32Array.from((sd['net.0.weight'] as number[][]).flat()); this.b0 = Float32Array.from(sd['net.0.bias']);
    this.W1 = Float32Array.from((sd['net.2.weight'] as number[][]).flat()); this.b1 = Float32Array.from(sd['net.2.bias']);
    this.W2 = Float32Array.from((sd['net.4.weight'] as number[][]).flat()); this.b2 = Float32Array.from(sd['net.4.bias']);
  }
  reset() {}
  step(obs: Float32Array): Float32Array {
    for (let i = 0; i < 256; i++) { let s = this.b0[i]; for (let j = 0; j < 18; j++) s += this.W0[i * 18 + j] * obs[j]; this.h0[i] = Math.tanh(s); }
    for (let i = 0; i < 256; i++) { let s = this.b1[i]; for (let j = 0; j < 256; j++) s += this.W1[i * 256 + j] * this.h0[j]; this.h1[i] = Math.tanh(s); }
    for (let o = 0; o < 8; o++) { let s = this.b2[o]; for (let j = 0; j < 256; j++) s += this.W2[o * 256 + j] * this.h1[j]; this.out[o] = Math.tanh(s); }
    return this.out;
  }
}

class HeavyLstm128 implements Policy {
  private Wih: Float32Array; private Whh: Float32Array; private bih: Float32Array; private bhh: Float32Array;
  private Wo: Float32Array; private bo: Float32Array;
  private h = new Float32Array(128); private c = new Float32Array(128); private out = new Float32Array(8);
  constructor(p: string) {
    const sd = JSON.parse(fs.readFileSync(p, 'utf-8'));
    this.Wih = Float32Array.from((sd['lstm.weight_ih_l0'] as number[][]).flat());
    this.Whh = Float32Array.from((sd['lstm.weight_hh_l0'] as number[][]).flat());
    this.bih = Float32Array.from(sd['lstm.bias_ih_l0']); this.bhh = Float32Array.from(sd['lstm.bias_hh_l0']);
    this.Wo = Float32Array.from((sd['head.weight'] as number[][]).flat()); this.bo = Float32Array.from(sd['head.bias']);
  }
  reset() { this.h.fill(0); this.c.fill(0); }
  step(obs: Float32Array): Float32Array {
    const H = 128, hn = new Float32Array(H), sig = (x: number) => 1 / (1 + Math.exp(-x));
    for (let k = 0; k < H; k++) {
      let gi = this.bih[k] + this.bhh[k], gf = this.bih[H + k] + this.bhh[H + k], gg = this.bih[2 * H + k] + this.bhh[2 * H + k], go = this.bih[3 * H + k] + this.bhh[3 * H + k];
      for (let j = 0; j < 18; j++) { const x = obs[j]; gi += this.Wih[k * 18 + j] * x; gf += this.Wih[(H + k) * 18 + j] * x; gg += this.Wih[(2 * H + k) * 18 + j] * x; go += this.Wih[(3 * H + k) * 18 + j] * x; }
      for (let j = 0; j < H; j++) { const hj = this.h[j]; gi += this.Whh[k * H + j] * hj; gf += this.Whh[(H + k) * H + j] * hj; gg += this.Whh[(2 * H + k) * H + j] * hj; go += this.Whh[(3 * H + k) * H + j] * hj; }
      this.c[k] = sig(gf) * this.c[k] + sig(gi) * Math.tanh(gg);
      hn[k] = sig(go) * Math.tanh(this.c[k]);
    }
    this.h.set(hn);
    for (let o = 0; o < 8; o++) { let s = this.bo[o]; for (let j = 0; j < H; j++) s += this.Wo[o * H + j] * this.h[j]; this.out[o] = Math.tanh(s); }
    return this.out;
  }
}

class TunedFsmT1 implements Policy {
  private latched = false; private out = new Float32Array(8);
  constructor(private p: any) {}
  reset() { this.latched = false; }
  step(obs: Float32Array): Float32Array {
    const contacted = obs[14] > 0.5;
    if (contacted) this.latched = true;
    const ttiApprox = obs[12] * 0.5;
    const shouldGrab = this.latched || contacted || obs[10] > this.p.loomThresh || (ttiApprox < this.p.ttiThresh && obs[11] > this.p.proxThresh);
    this.out[0] = (contacted || this.latched) ? this.p.postCushionX : 0.05;
    this.out[1] = 0.0;
    this.out[2] = (contacted || this.latched) ? 0.05 : -0.02;
    this.out[3] = (contacted || this.latched) ? this.p.postVelX : 0.0;
    this.out[4] = this.p.prePitch;
    this.out[5] = shouldGrab ? this.p.grabClosure : this.p.preClosure;
    this.out[6] = shouldGrab ? 0.48 : -0.25;
    this.out[7] = shouldGrab ? 0.72 : -0.20;
    return this.out;
  }
}

class TunedFsmT2 implements Policy {
  private st: 'approach' | 'grab' | 'lift' | 'transport' | 'release' = 'approach';
  private grabSteps = 0; private alphaCmd = -1.0; private out = new Float32Array(8);
  constructor(private p: any) {}
  reset() { this.st = 'approach'; this.grabSteps = 0; this.alphaCmd = -1.0; }
  step(obs: Float32Array): Float32Array {
    const horizB = obs[9], pocketB = obs[10], horizT = obs[11], partsNorm = obs[13], lifted = obs[17] > 0.5;
    const eeZ = obs[14] * 0.16 + 0.34;
    if (this.st === 'approach') { if (pocketB > this.p.pocketThresh) { this.st = 'grab'; this.grabSteps = 0; } }
    else if (this.st === 'grab') {
      this.grabSteps++;
      if (this.grabSteps > this.p.grabStepsMin && partsNorm >= 0.33) this.st = 'lift';
      else if (this.grabSteps > 140 && partsNorm < 0.17) this.st = 'approach';
    } else if (this.st === 'lift') {
      if (lifted || eeZ > this.p.liftZThresh) this.st = 'transport';
    } else if (this.st === 'transport') {
      if (horizT > this.p.releaseHorizThresh) this.st = 'release';
    }
    if (this.st === 'approach') { this.alphaCmd = -1.0; this.out.set([0, 0, horizB > 0.55 ? -0.35 : 0.38, -1.0, 0, -0.88, -0.25, -0.20]); }
    else if (this.st === 'grab') { this.alphaCmd = -1.0; this.out.set([0, 0, -0.38, -1.0, 0, 0.94, 0.40, 0.65]); }
    else if (this.st === 'lift') { this.alphaCmd = -1.0; this.out.set([0, 0, this.p.liftZOffset, -1.0, 0, 0.96, 0.45, 0.70]); }
    else if (this.st === 'transport') {
      this.alphaCmd = this.p.transportRatePerStep > 0 ? Math.min(1.0, this.alphaCmd + this.p.transportRatePerStep) : 1.0;
      this.out.set([0, 0, 0.55, this.alphaCmd, 0, 0.96, 0.45, 0.70]);
    } else {
      this.alphaCmd = 1.0;
      this.out.set([0, 0, this.p.releaseZOffset, 1.0, 0, this.p.releaseClosure, -0.35, -0.25]);
    }
    return this.out;
  }
}

class HeavyBridge {
  private proc: ReturnType<typeof spawn>; private rl: readline.Interface;
  private queue: ((v: number[][]) => void)[] = []; private readyRes!: () => void; public ready: Promise<void>;
  constructor(useCuda = true) {
    this.ready = new Promise((r) => { this.readyRes = r; });
    const pyArgs = useCuda ? [SERVER_PY, '--cuda'] : [SERVER_PY];
    this.proc = spawn(PY_EXE, pyArgs, { stdio: ['pipe', 'pipe', 'inherit'] });
    this.rl = readline.createInterface({ input: this.proc.stdout! });
    this.rl.on('line', (line) => {
      const msg = JSON.parse(line);
      if (msg.ready) { this.readyRes(); return; }
      this.queue.shift()?.(msg.chunk);
    });
  }
  predict(task: 'baseball' | 'bin_sorting' | 'clear_red', model: 'act_tf' | 'diffusion1d', hist: number[][]): Promise<number[][]> {
    return new Promise((res) => { this.queue.push(res); this.proc.stdin!.write(JSON.stringify({ cmd: 'predict', task, model, hist }) + '\n'); });
  }
  close() { try { this.proc.stdin!.write(JSON.stringify({ cmd: 'quit' }) + '\n'); } catch {} this.rl.close(); this.proc.kill(); }
}

class ChunkedGenPolicy implements Policy {
  private hist: number[][] = []; private chunk: number[][] = []; private idx = 0;
  private pending: { deliverAt: number; chunk: number[][] } | null = null;
  private stepCount = 0; private nextQuery = 0; private out = new Float32Array(8);
  constructor(
    private br: HeavyBridge, private task: 'baseball' | 'bin_sorting' | 'clear_red',
    private model: 'act_tf' | 'diffusion1d', private histLen: number, private execHorizon: number, private delaySteps = 0
  ) {}
  reset() { this.hist = []; this.chunk = []; this.idx = 0; this.pending = null; this.stepCount = 0; this.nextQuery = 0; }
  async step(obs: Float32Array): Promise<Float32Array> {
    this.hist.push(Array.from(obs));
    if (this.hist.length > this.histLen) this.hist.shift();
    if (this.stepCount >= this.nextQuery && this.pending === null) {
      const pad = [...this.hist]; while (pad.length < this.histLen) pad.unshift(pad[0]);
      const ch = await this.br.predict(this.task, this.model, pad);
      if (this.delaySteps <= 0) { this.chunk = ch; this.idx = 0; }
      else this.pending = { deliverAt: this.stepCount + this.delaySteps, chunk: ch };
      this.nextQuery = this.stepCount + Math.max(this.execHorizon, this.delaySteps);
    }
    if (this.pending && this.stepCount >= this.pending.deliverAt) { this.chunk = this.pending.chunk; this.idx = 0; this.pending = null; }
    if (this.chunk.length > 0) {
      const r = this.chunk[Math.min(this.idx++, this.chunk.length - 1)];
      for (let i = 0; i < 8; i++) this.out[i] = r[i];
    } else {
      this.out.set(this.task === 'baseball' ? [0, 0, 0, 0, -0.25, -0.8, 0, 0] : [0, 0, 0.35, -1.0, 0, -0.8, 0, 0]);
    }
    this.stepCount++;
    return this.out;
  }
}

function loadCompactPolicy(ckpt: any, mode: 'fp64' | 'w8a32' = 'fp64'): Policy {
  const arch = ckpt.arch as CompactArchId;
  if (arch === 'full_dna' || arch === 'single_tau' || arch === 'no_l2') return new DnaCore(ckpt.genome, mode);
  if (arch === 'ctrnn') return new CtrnnCore(Float64Array.from(ckpt.rawVec), 0.010);
  if (arch === 'compact_mlp') return new CompactMlpCore(Float64Array.from(ckpt.rawVec));
  return new Linear152Core(ckpt.rawVec, mode);
}

function selectValBestCheckpoint(task: TaskId, arch: CompactArchId): any {
  const seeds = [101, 202, 303, 404, 505];
  let best: any = null;
  for (const s of seeds) {
    const p = path.join(CKPT_DIR, `s2_${task}_${arch}_s${s}.json`);
    const c = JSON.parse(fs.readFileSync(p, 'utf-8'));
    if (!best || c.bestVal40 > best.bestVal40 || (c.bestVal40 === best.bestVal40 && c.bestValScore > best.bestValScore)) {
      best = c;
    }
  }
  return best;
}

interface VisualDropoutSpec {
  rate: number;      // target time-averaged visual dropout rate (e.g., 0.20, 0.40)
  minTicks: number;  // e.g., 10 (20 ms)
  maxTicks: number;  // e.g., 20 (40 ms)
}

interface PhysPerturb {
  massScale?: number; frictionScale?: number; absFrictionMu?: number;
  gainScale?: number; noise?: PerceptionNoiseConfig; handTorqueLimitNm?: number; handDampingZeta?: number;
  vxRange?: [number, number]; spinMax?: number; forceBlind?: boolean; delayMs?: number; directZoh?: boolean;
  visualDropout?: VisualDropoutSpec;
}

function applyPhys(engine: MujocoEngine, bodyName: string, p: PhysPerturb) {
  const m = engine.model!, d = engine.data!, bid = engine.getBodyId(bodyName);
  const origMass = m.body_mass[bid], origIn = [m.body_inertia[bid * 3], m.body_inertia[bid * 3 + 1], m.body_inertia[bid * 3 + 2]];
  const origFric = Float64Array.from(m.geom_friction), origSol = Float64Array.from(m.geom_solref);
  const sq = Float64Array.from(d.qpos), sv = Float64Array.from(d.qvel);
  if (p.massScale && p.massScale !== 1) {
    m.body_mass[bid] *= p.massScale;
    for (let k = 0; k < 3; k++) m.body_inertia[bid * 3 + k] *= p.massScale;
    engine.mj.mj_setConst(m, d); d.qpos.set(sq); d.qvel.set(sv);
  }
  if (p.frictionScale && p.frictionScale !== 1) for (let i = 0; i < m.ngeom * 3; i++) m.geom_friction[i] *= p.frictionScale;
  if (p.absFrictionMu !== undefined || p.handDampingZeta !== undefined) {
    for (let gi = 0; gi < m.ngeom; gi++) {
      const gn = engine.mj.mj_id2name(m, engine.mj.mjtObj.mjOBJ_GEOM.value, gi) || '';
      const isH = /^(palm_|thumb_|index_|middle_|ring_|pinky_)/.test(gn);
      const isB = gn === 'baseball_geom' || gn === 'blue_ball_geom' || gn.startsWith('red_ball_');
      if (p.absFrictionMu !== undefined && (isH || isB)) m.geom_friction[gi * 3] = p.absFrictionMu;
      if (p.handDampingZeta !== undefined && isH) m.geom_solref[gi * 2 + 1] = p.handDampingZeta;
    }
  }
  engine.forward();
  return () => {
    m.body_mass[bid] = origMass;
    for (let k = 0; k < 3; k++) m.body_inertia[bid * 3 + k] = origIn[k];
    engine.mj.mj_setConst(m, d);
    m.geom_friction.set(origFric); m.geom_solref.set(origSol);
  };
}

class VisualBurstDropout {
  private rng: SeededRNG;
  private remaining = 0;
  private pOn = 0;
  private lastObjPos: [number, number, number] | null = null;
  private lastObjVel: [number, number, number] | null = null;
  private lastRed: [number, number, number] | null = null;
  constructor(private spec: VisualDropoutSpec | undefined, seed: number) {
    this.rng = new SeededRNG(seed * 919 + Math.round((spec?.rate ?? 0) * 1000) + 17);
    if (spec && spec.rate > 0) {
      const meanDur = 0.5 * (spec.minTicks + spec.maxTicks);
      this.pOn = spec.rate / Math.max(1e-6, (1 - spec.rate) * meanDur);
    }
  }
  apply(obs: AgentObservation): AgentObservation {
    if (!this.spec || this.spec.rate <= 0) return obs;
    if (this.lastObjPos === null) {
      this.lastObjPos = [...obs.objectPos];
      this.lastObjVel = [...obs.objectVel];
      if (obs.extra.redX !== undefined) this.lastRed = [obs.extra.redX, obs.extra.redY ?? 0, obs.extra.redZ ?? 0];
      return obs;
    }
    let dropped = false;
    if (this.remaining > 0) {
      dropped = true;
      this.remaining--;
    } else if (this.rng.next() < this.pOn) {
      dropped = true;
      const span = this.spec.maxTicks - this.spec.minTicks + 1;
      this.remaining = this.spec.minTicks + Math.floor(this.rng.next() * span) - 1;
    }
    if (!dropped) {
      this.lastObjPos = [...obs.objectPos];
      this.lastObjVel = [...obs.objectVel];
      if (obs.extra.redX !== undefined) this.lastRed = [obs.extra.redX, obs.extra.redY ?? 0, obs.extra.redZ ?? 0];
      return obs;
    }
    // Hold stale visual camera measurements while keeping 500 Hz proprioception & 6-part tactile live!
    const extraCopy = { ...obs.extra };
    if (this.lastRed) {
      extraCopy.redX = this.lastRed[0];
      extraCopy.redY = this.lastRed[1];
      extraCopy.redZ = this.lastRed[2];
    }
    return {
      ...obs,
      objectPos: [...this.lastObjPos],
      objectVel: [...this.lastObjVel],
      extra: extraCopy
    };
  }
}

async function runT1(engine: MujocoEngine, sc: BaseballCatchScenario, pol: Policy, seed: number, p: PhysPerturb) {
  const rng = new SeededRNG(seed * 193 + 11);
  const spinMax = p.spinMax ?? 1.1;
  const spin = Number(rng.range(-spinMax, spinMax).toFixed(3));
  const usePrior = p.forceBlind ? false : (seed % 10 !== 1 && seed % 10 !== 6);
  const spinEst = usePrior ? spin * 0.95 : 0;
  setPerceptionNoiseSeed(seed * 31 + 7);
  sc.reset(engine, seed, { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 }, usePrior ? 2 : 1);
  if (p.vxRange) {
    const adr = engine.getJointQposAdr('baseball_free'), dof = engine.getJointDofAdr('baseball_free');
    const d = engine.data!;
    const speed = rng.range(p.vxRange[0], p.vxRange[1]);
    const tFlight = (d.qpos[adr] - 0.58) / speed;
    const ty = rng.range(-0.29, 0.29), tz = rng.range(0.57, 0.87);
    d.qvel[dof] = -speed;
    d.qvel[dof + 1] = (ty - d.qpos[adr + 1] - 0.5 * spin * tFlight * tFlight) / tFlight;
    d.qvel[dof + 2] = (tz - d.qpos[adr + 2] + 0.5 * 9.81 * tFlight * tFlight) / tFlight;
    engine.forward();
  }
  const restore = applyPhys(engine, 'baseball', p);
  pol.reset();
  const dropout = new VisualBurstDropout(p.visualDropout, seed);
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const dSteps = Math.round((p.delayMs ?? 0) / 2);
  const queue: Float32Array[] = [];
  let heldArm: Float64Array | null = null, heldHand: Float64Array | null = null;
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const rawObs = sc.getObservation(engine);
    const obs = dropout.apply(rawObs);
    const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsB, p.noise);
    const raw = await pol.step(obsB, engine.dt);
    let out = raw;
    if (dSteps > 0 && !p.directZoh) { queue.push(Float32Array.from(raw)); out = queue.length > dSteps ? queue.shift()! : new Float32Array([0, 0, 0, 0, -0.25, -0.8, 0, 0]); }
    const act = decodeBaseballMotorReadout(obs, out, GAINS, spinEst, tB, { projY: enc.projY, projZ: enc.projZ });
    if (dSteps > 0 && p.directZoh) {
      if (s % dSteps === 0 || !heldArm) { heldArm = Float64Array.from(act.torques); heldHand = Float64Array.from(act.handTorques); }
      act.torques = Float64Array.from(heldArm); act.handTorques = Float64Array.from(heldHand!);
    }
    if (p.gainScale && p.gainScale !== 1) {
      for (let i = 0; i < 6; i++) act.torques[i] = obs.qfrcBias[i] + (act.torques[i] - obs.qfrcBias[i]) * p.gainScale;
      for (let i = 0; i < 15; i++) act.handTorques[i] = obs.handQfrcBias[i] + (act.handTorques[i] - obs.handQfrcBias[i]) * p.gainScale;
    }
    if (p.handTorqueLimitNm !== undefined) {
      const lim = p.handTorqueLimitNm;
      for (let i = 0; i < 15; i++) act.handTorques[i] = clamp(act.handTorques[i], -lim, lim);
    }
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }
  const ev = sc.evaluateTrial(engine);
  const energyJ = engine.metrics.mechanicalEnergyJ;
  restore();
  return { success: ev.success, energyJ };
}

async function runT2(engine: MujocoEngine, sc: BinPickAndPlaceScenario, pol: Policy, seed: number, p: PhysPerturb) {
  setPerceptionNoiseSeed(seed * 31 + 7);
  sc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' });
  sc.reset(engine, seed, { ...DEFAULT_DISTURBANCE }, 1);
  const restore = applyPhys(engine, 'blue_ball', p);
  pol.reset();
  const dropout = new VisualBurstDropout(p.visualDropout, seed);
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const dSteps = Math.round((p.delayMs ?? 0) / 2);
  const queue: Float32Array[] = [];
  let heldArm: Float64Array | null = null, heldHand: Float64Array | null = null;
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const rawObs = sc.getObservation(engine);
    const obs = dropout.apply(rawObs);
    const enc = encodeBinSortingObs(obs, obsB, p.noise);
    const raw = await pol.step(obsB, engine.dt);
    let out = raw;
    if (dSteps > 0 && !p.directZoh) { queue.push(Float32Array.from(raw)); out = queue.length > dSteps ? queue.shift()! : new Float32Array([0, 0, 0.35, -1, 0, -0.8, 0, 0]); }
    const act = decodeBinSortingMotorReadout(obs, out, GAINS, tB, enc);
    if (dSteps > 0 && p.directZoh) {
      if (s % dSteps === 0 || !heldArm) { heldArm = Float64Array.from(act.torques); heldHand = Float64Array.from(act.handTorques); }
      act.torques = Float64Array.from(heldArm); act.handTorques = Float64Array.from(heldHand!);
    }
    if (p.gainScale && p.gainScale !== 1) {
      for (let i = 0; i < 6; i++) act.torques[i] = obs.qfrcBias[i] + (act.torques[i] - obs.qfrcBias[i]) * p.gainScale;
      for (let i = 0; i < 15; i++) act.handTorques[i] = obs.handQfrcBias[i] + (act.handTorques[i] - obs.handQfrcBias[i]) * p.gainScale;
    }
    if (p.handTorqueLimitNm !== undefined) {
      const lim = p.handTorqueLimitNm;
      for (let i = 0; i < 15; i++) act.handTorques[i] = clamp(act.handTorques[i], -lim, lim);
    }
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }
  const ev = sc.evaluateTrial(engine);
  const energyJ = engine.metrics.mechanicalEnergyJ;
  restore();
  return { success: ev.success, energyJ };
}

async function evalBatch(fn: (seed: number) => Promise<{ success: boolean; energyJ: number }>, seeds: number[]) {
  let ok = 0, eSum = 0;
  const passVec: number[] = [];
  for (const s of seeds) {
    const r = await fn(s);
    if (r.success) ok++;
    passVec.push(r.success ? 1 : 0);
    eSum += r.energyJ;
  }
  return { ok, n: seeds.length, pct: Number(((ok / seeds.length) * 100).toFixed(2)), ci: wilsonCI(ok, seeds.length), meanE: Number((eSum / seeds.length).toFixed(2)), passVec };
}

function setupClutter(engine: MujocoEngine, K: number, seed: number) {
  const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: K, includeAuxBinC: true });
  engine.loadXml(xml, `s2_clutter_k${K}.xml`);
  engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0, 0]);
  engine.setHandQpos([-0.30,-0.44,-0.14,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06]);
  const blueAdr = engine.getJointQposAdr('blue_ball_free'), blueDof = engine.getJointDofAdr('blue_ball_free');
  const redAdrs = Array.from({ length: K }, (_, i) => engine.getJointQposAdr(`red_ball_${i + 1}_free`));
  const redDofs = Array.from({ length: K }, (_, i) => engine.getJointDofAdr(`red_ball_${i + 1}_free`));
  const rng = new SeededRNG(seed * 613 + K * 997 + 41);
  const ballZ = BIN_A[2] + 0.044;
  const minSep = K <= 2 ? 0.115 : K <= 4 ? 0.088 : K <= 6 ? 0.080 : K <= 8 ? 0.077 : 0.0755;
  const pts: [number, number][] = [[BIN_A[0] + rng.range(-0.072, 0.072), BIN_A[1] + rng.range(-0.072, 0.072)]];
  for (let i = 0; i < K; i++) {
    let pl: [number, number] | null = null;
    for (let a = 0; a < 300; a++) {
      const rx = BIN_A[0] + rng.range(-0.104, 0.104), ry = BIN_A[1] + rng.range(-0.104, 0.104);
      if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= minSep)) { pl = [rx, ry]; break; }
    }
    if (!pl) {
      outer: for (let gx = -0.102; gx <= 0.102; gx += 0.024) for (let gy = -0.102; gy <= 0.102; gy += 0.024) {
        const rx = BIN_A[0] + gx, ry = BIN_A[1] + gy;
        if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= 0.0745)) { pl = [rx, ry]; break outer; }
      }
    }
    pts.push(pl ?? [BIN_A[0] + rng.range(-0.10, 0.10), BIN_A[1] + rng.range(-0.10, 0.10)]);
  }
  const setB = (a: number, x: number, y: number) => {
    engine.data!.qpos[a] = x; engine.data!.qpos[a + 1] = y; engine.data!.qpos[a + 2] = ballZ;
    engine.data!.qpos[a + 3] = 1; engine.data!.qpos[a + 4] = 0; engine.data!.qpos[a + 5] = 0; engine.data!.qpos[a + 6] = 0;
  };
  setB(blueAdr, pts[0][0], pts[0][1]);
  for (let i = 0; i < K; i++) setB(redAdrs[i], pts[i + 1][0], pts[i + 1][1]);
  engine.forward(); engine.resetMetrics();
  return { blueAdr, blueDof, redAdrs, redDofs };
}

function makeClutterObs(engine: MujocoEngine, objAdr: number, objDof: number, goalBin: [number, number, number], otherAdrs: number[]): AgentObservation {
  const { q, qd, qfrcBias } = engine.getArmState(), { handQ, handQd, handQfrcBias } = engine.getHandState();
  const eePos = engine.getEndEffectorPos(), eeMat = engine.getEndEffectorMat(), { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
  const d = engine.data!, hc = engine.metrics.handContact;
  let nearO: [number, number, number] = [0.50, -0.16, 0.284], bd = Infinity;
  for (const adr of otherAdrs) {
    const px = d.qpos[adr], py = d.qpos[adr + 1], pz = d.qpos[adr + 2];
    const dist = Math.hypot(px - eePos[0], py - eePos[1], pz - eePos[2]);
    if (dist < bd) { bd = dist; nearO = [px, py, pz]; }
  }
  return {
    scenario: 'bin_sorting', simTime: engine.metrics.simTime, dt: engine.dt,
    q, qd, qfrcBias, handQ, handQd, handQfrcBias, eePos, eeVel, eeMat, jacP, jacR,
    objectPos: [d.qpos[objAdr], d.qpos[objAdr + 1], d.qpos[objAdr + 2]],
    objectVel: [d.qvel[objDof], d.qvel[objDof + 1], d.qvel[objDof + 2]],
    targetPos: [goalBin[0], goalBin[1], goalBin[2] + 0.12],
    sloshAngles: [0, 0], sloshAngVels: [0, 0], impactForceN: hc.totalHandForceN, phase: 0,
    extra: { redX: nearO[0], redY: nearO[1], redZ: nearO[2], handContactN: hc.totalHandForceN, fingerPartsTouching: hc.activePartsCount }
  };
}

async function runSingleShot(engine: MujocoEngine, pol: Policy, K: number, seed: number) {
  const { blueAdr, blueDof, redAdrs } = setupClutter(engine, K, seed);
  engine.includeRedTactile = false;
  pol.reset();
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  let contacted = false, mask = 0, maxZ = BIN_A[2] + 0.044;
  for (let s = 0; s < 1100; s++) {
    const obs = makeClutterObs(engine, blueAdr, blueDof, BIN_B, redAdrs);
    const enc = encodeBinSortingObs(obs, obsB);
    const act = decodeBinSortingMotorReadout(obs, await pol.step(obsB, engine.dt), GAINS, tB, enc);
    engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
    const hc = engine.metrics.handContact;
    if (hc.totalHandForceN > 0.2 && hc.activePartsCount >= 2) { contacted = true; mask |= hc.activePartsMask; }
    if (engine.data!.qpos[blueAdr + 2] > maxZ) maxZ = engine.data!.qpos[blueAdr + 2];
  }
  const d = engine.data!;
  let parts = 0; for (let b = 0; b < 6; b++) if (mask & (1 << b)) parts++;
  const bInB = isIn([d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]], BIN_B, 0.142);
  const noRedInB = !redAdrs.some((a) => isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_B, 0.148));
  const allRedInA = redAdrs.every((a) => isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_A, 0.145));
  const clean = contacted && parts >= 3 && maxZ >= BIN_A[2] + 0.13 && bInB;
  return { success: clean && allRedInA, blueCleanNoRedInB: clean && noRedInB, energyJ: engine.metrics.mechanicalEnergyJ };
}

async function runRetryOnly(engine: MujocoEngine, pickPol: Policy, K: number, seed: number, maxPasses = 4) {
  const { blueAdr, blueDof, redAdrs } = setupClutter(engine, K, seed);
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const hoverReturn = (durS = 0.72) => {
    const steps = Math.round(durS / engine.dt);
    const qHover = [-0.42, 0.34, 1.38, -0.15, 0, 0];
    const hHover = [-0.30,-0.44,-0.14,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06];
    const kpArm = [110, 120, 110, 32, 24, 24], kdArm = [22, 24, 22, 5.5, 4.0, 4.0];
    const armTau = new Float64Array(6), handTau = new Float64Array(15);
    for (let s = 0; s < steps; s++) {
      const { q, qd, qfrcBias } = engine.getArmState(), { handQ, handQd, handQfrcBias } = engine.getHandState();
      const qTarget = s < 110 ? [q[0], 0.15, 1.25, Math.PI / 2 - 1.40, 0, 0] : qHover;
      for (let i = 0; i < 6; i++) armTau[i] = qfrcBias[i] + kpArm[i] * (qTarget[i] - q[i]) - kdArm[i] * qd[i];
      for (let i = 0; i < 15; i++) handTau[i] = handQfrcBias[i] + 9.0 * (hHover[i] - handQ[i]) - 0.9 * handQd[i];
      engine.clearExternalForces(); engine.setArmTorques(armTau); engine.setHandTorques(handTau); engine.step();
    }
  };
  let contacted = false, mask = 0, maxBlueZ = BIN_A[2] + 0.044;
  const d = engine.data!;
  for (let pass = 0; pass < maxPasses; pass++) {
    const bPos: [number, number, number] = [d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]];
    if (isIn(bPos, BIN_B, 0.142) || !isIn(bPos, BIN_A, 0.148)) break;
    engine.includeRedTactile = false;
    engine.targetTactileGeomId = engine.getGeomId('blue_ball_geom');
    pickPol.reset();
    for (let s = 0; s < 1050; s++) {
      const obs = makeClutterObs(engine, blueAdr, blueDof, BIN_B, redAdrs);
      const enc = encodeBinSortingObs(obs, obsB);
      const act = decodeBinSortingMotorReadout(obs, await pickPol.step(obsB, engine.dt), GAINS, tB, enc);
      engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
      const hc = engine.metrics.handContact;
      if (hc.totalHandForceN > 0.2 && hc.activePartsCount >= 2) { contacted = true; mask |= hc.activePartsMask; }
      if (d.qpos[blueAdr + 2] > maxBlueZ) maxBlueZ = d.qpos[blueAdr + 2];
    }
    engine.targetTactileGeomId = -1;
    if (isIn([d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]], BIN_B, 0.142)) break;
    hoverReturn(0.72);
  }
  let parts = 0; for (let b = 0; b < 6; b++) if (mask & (1 << b)) parts++;
  const blueInB = isIn([d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]], BIN_B, 0.142);
  const allRedContained = redAdrs.every((a) => isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_A, 0.145) || isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_C, 0.135));
  const noRedInB = !redAdrs.some((a) => isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_B, 0.148));
  const clean = contacted && parts >= 3 && maxBlueZ >= BIN_A[2] + 0.13 && blueInB;
  return { success: clean && noRedInB, strictContained: clean && allRedContained, energyJ: Number(engine.metrics.mechanicalEnergyJ.toFixed(2)) };
}

async function main() {
  const args = process.argv.slice(2);
  const getArg = (k: string, def = '') => {
    const idx = args.indexOf(k);
    return idx >= 0 && args[idx + 1] ? args[idx + 1] : def;
  };
  const mode = getArg('--mode', 'compact500');
  const force = args.includes('--force');
  const SEV: PhysPerturb = { massScale: 1.4, frictionScale: 0.65, gainScale: 0.85, noise: { posStdM: 0.015, velStdMs: 0.15 } };

  const engine = new MujocoEngine();
  await engine.init();
  const bSc = new BaseballCatchScenario();
  const binSc = new BinPickAndPlaceScenario();

  if (mode === 'compact500') {
    const task = getArg('--task', 'baseball') as TaskId;
    const arch = getArg('--arch', 'full_dna') as CompactArchId;
    const seed = Number(getArg('--seed', '101'));
    const outPath = path.join(EVAL_SHARD_DIR, `eval500_${task}_${arch}_s${seed}.json`);
    if (!force && fs.existsSync(outPath)) {
      console.log(`[SKIP] ${path.basename(outPath)}`);
      process.exit(0);
    }
    const ckpt = JSON.parse(fs.readFileSync(path.join(CKPT_DIR, `s2_${task}_${arch}_s${seed}.json`), 'utf-8'));
    const seeds = task === 'baseball' ? FRESH_T1_500 : FRESH_T2_500;
    const runFn = (pol: Policy, p: PhysPerturb) => (s: number) =>
      task === 'baseball' ? runT1(engine, bSc, pol, s, p) : runT2(engine, binSc, pol, s, p);
    const t0 = performance.now();
    const polFp64 = loadCompactPolicy(ckpt, 'fp64');
    const nom = await evalBatch(runFn(polFp64, {}), seeds);
    const dr = await evalBatch(runFn(polFp64, SEV), seeds);
    let w8Nom = null, w8Dr = null;
    if (arch === 'full_dna' || arch === 'single_tau' || arch === 'no_l2' || arch === 'linear_152') {
      const polW8 = loadCompactPolicy(ckpt, 'w8a32');
      w8Nom = await evalBatch(runFn(polW8, {}), seeds);
      w8Dr = await evalBatch(runFn(polW8, SEV), seeds);
    }
    const out = {
      gitCommit: GIT_HASH, generatedAt: new Date().toISOString(),
      task, arch, trainSeed: seed,
      stage2Val40: ckpt.bestVal40, stage2ValNom20: ckpt.bestValNom20, stage2ValMod20: ckpt.bestValMod20,
      stage2ValScore: ckpt.bestValScore, bestStage2Gen: ckpt.bestStage2Gen,
      nom, dr, w8Nom, w8Dr,
      elapsedSec: Number(((performance.now() - t0) / 1000).toFixed(1))
    };
    fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
    console.log(`[EVAL500 ${task}/${arch}/s${seed}] V_val=${ckpt.bestVal40}/40 | Nom=${nom.pct}% (${nom.meanE}J) DR=${dr.pct}% (${dr.meanE}J)${w8Nom ? ` | W8=${w8Nom.pct}%/${w8Dr!.pct}%` : ''} | ${out.elapsedSec}s`);
    process.exit(0);
  }

  if (mode === 'heavy500') {
    const task = getArg('--task', 'baseball') as TaskId;
    const outPath = path.join(S2_DIR, `eval_heavy500_${task}.json`);
    const fsmMeta = JSON.parse(fs.readFileSync(path.join(BENCH_DIR, 'p1_2_fsm_diagnosis_and_tuning.json'), 'utf-8'));
    const br = new HeavyBridge(true);
    await br.ready;
    const seeds = task === 'baseball' ? FRESH_T1_500 : FRESH_T2_500;
    const runFn = (pol: Policy, p: PhysPerturb) => (s: number) =>
      task === 'baseball' ? runT1(engine, bSc, pol, s, p) : runT2(engine, binSc, pol, s, p);
    const neutralVals = task === 'bin_sorting' ? [0, 0, -0.35, -1.0, 0, -0.65, 0, 0] : [0, 0, 0, 0, -0.25, -0.55, 0, 0];
    const pols: Record<string, Policy> = {
      Zero_Output: new ConstantCore([0, 0, 0, 0, 0, 0, 0, 0]),
      Neutral_Constant: new ConstantCore(neutralVals),
      FSM_Tuned: task === 'baseball' ? new TunedFsmT1(fsmMeta.task1.tunedParams) : new TunedFsmT2(fsmMeta.task2.tunedParams),
      Heavy_MLP256: new HeavyMlp256(path.join(MODEL_DIR, `${task}_mlp256.json`)),
      Heavy_LSTM128: new HeavyLstm128(path.join(MODEL_DIR, `${task}_lstm128.json`)),
      ACT_0ms: new ChunkedGenPolicy(br, task, 'act_tf', 8, 8, 0),
      ACT_4ms_CPU: new ChunkedGenPolicy(br, task, 'act_tf', 8, 8, 2),
      Diffusion_0ms: new ChunkedGenPolicy(br, task, 'diffusion1d', 4, 16, 0),
      Diffusion_14ms_CPU: new ChunkedGenPolicy(br, task, 'diffusion1d', 4, 16, 7),
    };
    const out: any = { gitCommit: GIT_HASH, generatedAt: new Date().toISOString(), task, n: 500, models: {} };
    for (const [nm, pol] of Object.entries(pols)) {
      const t0 = performance.now();
      const nom = await evalBatch(runFn(pol, {}), seeds);
      const dr = await evalBatch(runFn(pol, SEV), seeds);
      out.models[nm] = { nom, dr };
      console.log(`[HEAVY500 ${task}/${nm}] Nom=${nom.pct}% (${nom.meanE}J) DR=${dr.pct}% (${dr.meanE}J) | ${((performance.now() - t0) / 1000).toFixed(1)}s`);
    }
    fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
    br.close();
    process.exit(0);
  }

  if (mode === 'stress') {
    const archArg = getArg('--arch', 'linear_152');
    const outPath = path.join(S2_DIR, `eval_stress_${archArg}.json`);
    const out: any = { gitCommit: GIT_HASH, generatedAt: new Date().toISOString(), arch: archArg, physics: { task1: {}, task2: {} }, latency: { task1: {}, task2: {} }, latencyDirectZoh: { task1: {}, task2: {} }, tiersT1: {}, clutterSingleShot: {}, clutterRetryOnly: {} };
    let polT1: Policy, polT2: Policy;
    if (archArg === 'heavy_mlp256') {
      polT1 = new HeavyMlp256(path.join(MODEL_DIR, 'baseball_mlp256.json'));
      polT2 = new HeavyMlp256(path.join(MODEL_DIR, 'bin_sorting_mlp256.json'));
    } else if (archArg === 'heavy_lstm128') {
      polT1 = new HeavyLstm128(path.join(MODEL_DIR, 'baseball_lstm128.json'));
      polT2 = new HeavyLstm128(path.join(MODEL_DIR, 'bin_sorting_lstm128.json'));
    } else {
      const c1 = selectValBestCheckpoint('baseball', archArg as CompactArchId);
      const c2 = selectValBestCheckpoint('bin_sorting', archArg as CompactArchId);
      out.selectedSeeds = { baseball: c1.trainSeed, bin_sorting: c2.trainSeed, val40T1: c1.bestVal40, val40T2: c2.bestVal40 };
      polT1 = loadCompactPolicy(c1, 'fp64');
      polT2 = loadCompactPolicy(c2, 'fp64');
    }

    // 1. Realistic Physics Sensitivity (n=200 fresh untouched seeds)
    const physConds: [string, PhysPerturb][] = [
      ['default', {}],
      ['mu_1.5', { absFrictionMu: 1.5 }],
      ['mu_1.0', { absFrictionMu: 1.0 }],
      ['mu_0.8', { absFrictionMu: 0.8 }],
      ['mu_0.6', { absFrictionMu: 0.6 }],
      ['tau_1.5Nm', { handTorqueLimitNm: 1.5 }],
      ['tau_1.2Nm', { handTorqueLimitNm: 1.2 }],
      ['zeta_0.80', { handDampingZeta: 0.80 }],
      ['combined_realistic', { absFrictionMu: 0.8, handTorqueLimitNm: 1.5, handDampingZeta: 0.80 }],
    ];
    for (const [cid, p] of physConds) {
      out.physics.task1[cid] = await evalBatch((s) => runT1(engine, bSc, polT1, s, p), FRESH_T1_200);
      out.physics.task2[cid] = await evalBatch((s) => runT2(engine, binSc, polT2, s, p), FRESH_T2_200);
      console.log(`  [Stress/${archArg} Phys ${cid}] T1=${out.physics.task1[cid].pct}% | T2=${out.physics.task2[cid].pct}%`);
    }

    // 2. Latency Sweep (FIFO & Direct ZOH, n=200 fresh seeds)
    for (const ms of [0, 10, 20, 35, 100]) {
      out.latency.task1[`${ms}ms`] = await evalBatch((s) => runT1(engine, bSc, polT1, s, { delayMs: ms }), FRESH_T1_200);
      out.latency.task2[`${ms}ms`] = await evalBatch((s) => runT2(engine, binSc, polT2, s, { delayMs: ms }), FRESH_T2_200);
      out.latencyDirectZoh.task1[`${ms}ms`] = await evalBatch((s) => runT1(engine, bSc, polT1, s, { delayMs: ms, directZoh: true }), FRESH_T1_200);
      out.latencyDirectZoh.task2[`${ms}ms`] = await evalBatch((s) => runT2(engine, binSc, polT2, s, { delayMs: ms, directZoh: true }), FRESH_T2_200);
      console.log(`  [Stress/${archArg} Lat ${ms}ms] FIFO=${out.latency.task1[`${ms}ms`].pct}%/${out.latency.task2[`${ms}ms`].pct}% | ZOH=${out.latencyDirectZoh.task1[`${ms}ms`].pct}%/${out.latencyDirectZoh.task2[`${ms}ms`].pct}%`);
    }

    // 3. Task 1 5-Tier OOD Dynamic Stress (55001..55500, n=100/tier)
    const tiers = [
      { id: 'T1_Nominal', vxRange: [1.66, 2.30] as [number, number], spinMax: 1.1, noise: undefined, seedBase: 55001 },
      { id: 'T2_FastCurve', vxRange: [2.30, 3.00] as [number, number], spinMax: 1.8, noise: { posStdM: 0.008, velStdMs: 0.08 }, seedBase: 55101 },
      { id: 'T3_HighSpeed', vxRange: [3.00, 3.60] as [number, number], spinMax: 2.4, noise: { posStdM: 0.012, velStdMs: 0.12 }, seedBase: 55201 },
      { id: 'T4_Extreme', vxRange: [3.60, 4.20] as [number, number], spinMax: 3.0, noise: { posStdM: 0.018, velStdMs: 0.18 }, seedBase: 55301 },
      { id: 'T5_Limit', vxRange: [4.20, 4.80] as [number, number], spinMax: 3.5, noise: { posStdM: 0.025, velStdMs: 0.25 }, seedBase: 55401 },
    ];
    for (const t of tiers) {
      const seeds = Array.from({ length: 100 }, (_, i) => t.seedBase + i);
      out.tiersT1[t.id] = await evalBatch((s) => runT1(engine, bSc, polT1, s, { vxRange: t.vxRange, spinMax: t.spinMax, noise: t.noise }), seeds);
      console.log(`  [Stress/${archArg} ${t.id}] ${out.tiersT1[t.id].pct}%`);
    }

    // 4. Task 2 Clutter Scaling (K=2..10, Single-Shot n=100 + Retry-Only n=50)
    for (const K of [2, 4, 6, 8, 10]) {
      let ok = 0, noRedB = 0, eS = 0; const passVec: number[] = [];
      for (const s of CLUTTER_100) {
        const r = await runSingleShot(engine, polT2, K, s);
        if (r.success) ok++;
        if (r.blueCleanNoRedInB) noRedB++;
        passVec.push(r.success ? 1 : 0);
        eS += r.energyJ;
      }
      out.clutterSingleShot[`K${K}`] = { ok, n: 100, pct: ok, ci: wilsonCI(ok, 100), blueCleanNoRedInB_pct: noRedB, meanE: Number((eS / 100).toFixed(2)), passVec };

      let rOk = 0, rStrict = 0, rE = 0; const rPass: number[] = [], rStrictV: number[] = [];
      for (const s of CLUTTER_50) {
        const r = await runRetryOnly(engine, polT2, K, s, 4);
        if (r.success) rOk++;
        if (r.strictContained) rStrict++;
        rPass.push(r.success ? 1 : 0); rStrictV.push(r.strictContained ? 1 : 0);
        rE += r.energyJ;
      }
      out.clutterRetryOnly[`K${K}`] = {
        ok: rOk, n: 50, pct: Number(((rOk / 50) * 100).toFixed(1)), ci: wilsonCI(rOk, 50),
        strictOk: rStrict, strictPct: Number(((rStrict / 50) * 100).toFixed(1)), strictCi: wilsonCI(rStrict, 50),
        meanE: Number((rE / 50).toFixed(2)), passVec: rPass, strictVec: rStrictV
      };
      console.log(`  [Stress/${archArg} Clutter K=${K}] SS=${ok}%/${noRedB}% | Retry=${rOk * 2}%/${rStrict * 2}%`);
    }

    fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
    console.log(`[SAVED] ${outPath}`);
    process.exit(0);
  }

  if (mode === 'dropout') {
    const outPath = path.join(S2_DIR, 'eval_partial_obs_dropout.json');
    const compactArchs: CompactArchId[] = ['linear_152', 'compact_mlp', 'single_tau', 'full_dna', 'ctrnn'];
    const selectedMeta: Record<string, any> = {};
    const polsT1: Record<string, Policy> = {};
    const polsT2: Record<string, Policy> = {};
    for (const a of compactArchs) {
      const c1 = selectValBestCheckpoint('baseball', a);
      const c2 = selectValBestCheckpoint('bin_sorting', a);
      selectedMeta[a] = { t1Seed: c1.trainSeed, t1Val40: c1.bestVal40, t2Seed: c2.trainSeed, t2Val40: c2.bestVal40 };
      polsT1[a] = loadCompactPolicy(c1, 'fp64');
      polsT2[a] = loadCompactPolicy(c2, 'fp64');
    }
    polsT1.heavy_mlp256 = new HeavyMlp256(path.join(MODEL_DIR, 'baseball_mlp256.json'));
    polsT2.heavy_mlp256 = new HeavyMlp256(path.join(MODEL_DIR, 'bin_sorting_mlp256.json'));
    polsT1.heavy_lstm128 = new HeavyLstm128(path.join(MODEL_DIR, 'baseball_lstm128.json'));
    polsT2.heavy_lstm128 = new HeavyLstm128(path.join(MODEL_DIR, 'bin_sorting_lstm128.json'));

    const dropConds: [string, PhysPerturb][] = [
      ['nom_0pct', {}],
      ['drop20_20to40ms', { visualDropout: { rate: 0.20, minTicks: 10, maxTicks: 20 } }],
      ['drop40_20to40ms', { visualDropout: { rate: 0.40, minTicks: 10, maxTicks: 20 } }],
      ['drop40_60to100ms', { visualDropout: { rate: 0.40, minTicks: 30, maxTicks: 50 } }],
      ['drop40_20to40ms_modDR', { massScale: 1.25, frictionScale: 0.75, gainScale: 0.90, noise: { posStdM: 0.010, velStdMs: 0.10 }, visualDropout: { rate: 0.40, minTicks: 10, maxTicks: 20 } }],
    ];
    const out: any = {
      gitCommit: GIT_HASH, generatedAt: new Date().toISOString(), n: 500,
      selectedMeta, conditions: dropConds.map(([k]) => k),
      task1: {}, task2: {}
    };
    for (const [cid, p] of dropConds) {
      out.task1[cid] = {};
      out.task2[cid] = {};
      for (const nm of Object.keys(polsT1)) {
        out.task1[cid][nm] = await evalBatch((s) => runT1(engine, bSc, polsT1[nm], s, p), FRESH_T1_500);
        out.task2[cid][nm] = await evalBatch((s) => runT2(engine, binSc, polsT2[nm], s, p), FRESH_T2_500);
        console.log(`  [Dropout ${cid} ${nm}] T1=${out.task1[cid][nm].pct}% (${out.task1[cid][nm].meanE}J) | T2=${out.task2[cid][nm].pct}% (${out.task2[cid][nm].meanE}J)`);
      }
    }
    fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
    console.log(`[SAVED] ${outPath}`);
    process.exit(0);
  }

  throw new Error(`Unknown --mode=${mode}`);
}

main().catch((e) => { console.error(e); process.exit(1); });
