/**
 * Unified JCDE Upgrade Experimental Suite:
 *   Exp 1: Converged Heavy Baselines & Pareto Frontier (n=100 unseen seeds per task, Nominal + Severe DR)
 *   Exp 2: Task 1 Progressive 5-Tier Dynamic Stress Scaling (n=100 unseen seeds per tier)
 *   Exp 3: Task 2 High-Density Clutter Scaling (K in {2,4,6,8,10} Red distractors):
 *          - Regime 1: Single-Shot Direct Extraction (n=100 unseen seeds per K)
 *          - Regime 2: Interactive Decluttering via Solid Auxiliary Bin C (n=60 unseen seeds per K)
 *            comparing Single Universal 912 B Digital DNA Gene vs. 2-Gene 1,824 B Skill Bank
 *            vs. Heavy MLP-256, Heavy LSTM-128, and ACT Transformer under identical Bin-C coordinator.
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import readline from 'node:readline';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { buildScenarioMjcf } from '../src/physics/mjcfBuilder';
import { BaseballCatchScenario } from '../src/scenarios/baseballCatch';
import { BinPickAndPlaceScenario } from '../src/scenarios/binPickAndPlace';
import {
  encodeBaseballSpatioPhysicalObs,
  decodeBaseballMotorReadout,
  encodeBinSortingObs,
  decodeBinSortingMotorReadout,
  setPerceptionNoiseSeed,
  type PerceptionNoiseConfig
} from '../src/models/digitalDnaAgent';
import { DEFAULT_DISTURBANCE } from '../src/scenarios/baseScenario';
import { SeededRNG } from '../src/utils/prng';
import type { AgentObservation, DigitalDnaGenome, DisturbanceParams } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const PARETO_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'heavy_pareto');
const MODEL_DIR = path.join(PARETO_DIR, 'models');
const PY_EXE = String.raw`C:\Users\ahlee\.gemini\antigravity-cli\brain\db925981-356b-49c6-bab2-6a5d13a2ae64\scratch\pt_venv\Scripts\python.exe`;
const SERVER_PY = String.raw`C:\Users\ahlee\.gemini\antigravity-cli\brain\db925981-356b-49c6-bab2-6a5d13a2ae64\scratch\heavy_policy_server.py`;

const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_B: [number, number, number] = [0.56, +0.24, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

// ============================================================================
// Exact Finite-Sample Statistics
// ============================================================================
function wilsonCI(k: number, n: number): [number, number] {
  const z = 1.959963984540054;
  const p = k / n;
  const denom = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / denom;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Number((Math.max(0, c - h) * 100).toFixed(1)), Number((Math.min(1, c + h) * 100).toFixed(1))];
}
function logFact(n: number): number { let s = 0; for (let i = 2; i <= n; i++) s += Math.log(i); return s; }
function logChoose(n: number, k: number): number { return k < 0 || k > n ? -Infinity : logFact(n) - logFact(k) - logFact(n - k); }
function exactFisherP(k1: number, n1: number, k2: number, n2: number): number {
  const K = k1 + k2, N = n1 + n2;
  const pmf = (x: number) => Math.exp(logChoose(n1, x) + logChoose(n2, K - x) - logChoose(N, K));
  const pObs = pmf(k1);
  let p = 0;
  for (let x = Math.max(0, K - n2); x <= Math.min(n1, K); x++) {
    const px = pmf(x);
    if (px <= pObs + 1e-12) p += px;
  }
  return Number(Math.min(1, p).toExponential(2));
}
function exactMcNemarP(a: boolean[], b: boolean[]): number {
  let b10 = 0, b01 = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] && !b[i]) b10++;
    else if (!a[i] && b[i]) b01++;
  }
  const n = b10 + b01;
  if (n === 0) return 1.0;
  const kMin = Math.min(b10, b01);
  let tail = 0;
  for (let k = 0; k <= kMin; k++) tail += Math.exp(logChoose(n, k) - n * Math.log(2));
  return Number(Math.min(1, 2 * tail).toExponential(2));
}

// ============================================================================
// Policy Cores (Native Fast TS for DNA/FSM/MLP-256/LSTM-128 + RTX 3090 IPC for ACT/Diffusion)
// ============================================================================
interface ReadoutPolicy {
  reset(): void;
  step(obs: Float32Array, dt: number): Promise<Float32Array> | Float32Array;
}

class DnaCore implements ReadoutPolicy {
  v = new Float64Array(16);
  h = new Float64Array(8);
  out = new Float32Array(8);
  readonly cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  constructor(public g: DigitalDnaGenome) {}
  reset() { this.v.fill(0); this.h.fill(0); }
  step(obs: Float32Array, dt: number): Float32Array {
    const w = this.g.weights;
    for (let i = 0; i < 16; i++) {
      let pre = w.b_soma[i];
      const rp = i * 18;
      for (let j = 0; j < 18; j++) pre += w.W_phys[rp + j] * obs[j];
      const rm = i * 8;
      for (let k = 0; k < 8; k++) pre += w.W_mem[rm + k] * this.h[k];
      const tau = Math.max(dt, w.tau_m[i]);
      this.v[i] += (dt / tau) * (-this.v[i] + Math.tanh(pre));
    }
    for (let k = 0; k < 8; k++) {
      let proj = this.cues[k];
      const re = k * 16;
      for (let i = 0; i < 16; i++) proj += w.W_elig[re + i] * this.v[i];
      const dh = -w.alpha_mem[k] * this.h[k] + w.beta_mem[k] * Math.tanh(proj);
      this.h[k] = clamp(this.h[k] + dt * dh, -3, 3);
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

class HeavyMlp256Core implements ReadoutPolicy {
  private W0: Float32Array; private b0: Float32Array;
  private W1: Float32Array; private b1: Float32Array;
  private W2: Float32Array; private b2: Float32Array;
  private h0 = new Float32Array(256);
  private h1 = new Float32Array(256);
  private out = new Float32Array(8);
  constructor(jsonPath: string) {
    const sd = JSON.parse(fs.readFileSync(jsonPath, 'utf-8'));
    this.W0 = Float32Array.from((sd['net.0.weight'] as number[][]).flat());
    this.b0 = Float32Array.from(sd['net.0.bias']);
    this.W1 = Float32Array.from((sd['net.2.weight'] as number[][]).flat());
    this.b1 = Float32Array.from(sd['net.2.bias']);
    this.W2 = Float32Array.from((sd['net.4.weight'] as number[][]).flat());
    this.b2 = Float32Array.from(sd['net.4.bias']);
  }
  reset() {}
  step(obs: Float32Array): Float32Array {
    for (let i = 0; i < 256; i++) {
      let s = this.b0[i]; const r = i * 18;
      for (let j = 0; j < 18; j++) s += this.W0[r + j] * obs[j];
      this.h0[i] = Math.tanh(s);
    }
    for (let i = 0; i < 256; i++) {
      let s = this.b1[i]; const r = i * 256;
      for (let j = 0; j < 256; j++) s += this.W1[r + j] * this.h0[j];
      this.h1[i] = Math.tanh(s);
    }
    for (let o = 0; o < 8; o++) {
      let s = this.b2[o]; const r = o * 256;
      for (let j = 0; j < 256; j++) s += this.W2[r + j] * this.h1[j];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

class HeavyLstm128Core implements ReadoutPolicy {
  private Wih: Float32Array; private Whh: Float32Array;
  private bih: Float32Array; private bhh: Float32Array;
  private Wo: Float32Array; private bo: Float32Array;
  private h = new Float32Array(128);
  private c = new Float32Array(128);
  private out = new Float32Array(8);
  constructor(jsonPath: string) {
    const sd = JSON.parse(fs.readFileSync(jsonPath, 'utf-8'));
    this.Wih = Float32Array.from((sd['lstm.weight_ih_l0'] as number[][]).flat());
    this.Whh = Float32Array.from((sd['lstm.weight_hh_l0'] as number[][]).flat());
    this.bih = Float32Array.from(sd['lstm.bias_ih_l0']);
    this.bhh = Float32Array.from(sd['lstm.bias_hh_l0']);
    this.Wo = Float32Array.from((sd['head.weight'] as number[][]).flat());
    this.bo = Float32Array.from(sd['head.bias']);
  }
  reset() { this.h.fill(0); this.c.fill(0); }
  step(obs: Float32Array): Float32Array {
    const H = 128;
    const hNew = new Float32Array(H);
    const sig = (x: number) => 1 / (1 + Math.exp(-x));
    for (let k = 0; k < H; k++) {
      // PyTorch LSTM gate order: i, f, g, o
      let gi = this.bih[k] + this.bhh[k];
      let gf = this.bih[H + k] + this.bhh[H + k];
      let gg = this.bih[2 * H + k] + this.bhh[2 * H + k];
      let go = this.bih[3 * H + k] + this.bhh[3 * H + k];
      const ri = k * 18, rf = (H + k) * 18, rg = (2 * H + k) * 18, ro = (3 * H + k) * 18;
      for (let j = 0; j < 18; j++) {
        const x = obs[j];
        gi += this.Wih[ri + j] * x; gf += this.Wih[rf + j] * x; gg += this.Wih[rg + j] * x; go += this.Wih[ro + j] * x;
      }
      const hi = k * H, hf = (H + k) * H, hg = (2 * H + k) * H, ho = (3 * H + k) * H;
      for (let j = 0; j < H; j++) {
        const hj = this.h[j];
        gi += this.Whh[hi + j] * hj; gf += this.Whh[hf + j] * hj; gg += this.Whh[hg + j] * hj; go += this.Whh[ho + j] * hj;
      }
      const cNext = sig(gf) * this.c[k] + sig(gi) * Math.tanh(gg);
      this.c[k] = cNext;
      hNew[k] = sig(go) * Math.tanh(cNext);
    }
    this.h.set(hNew);
    for (let o = 0; o < 8; o++) {
      let s = this.bo[o]; const r = o * H;
      for (let j = 0; j < H; j++) s += this.Wo[r + j] * this.h[j];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

class ClassicalFsmBinCore implements ReadoutPolicy {
  private st: 'approach' | 'grab' | 'lift' | 'transport' | 'release' = 'approach';
  private grabSteps = 0;
  private out = new Float32Array(8);
  reset() { this.st = 'approach'; this.grabSteps = 0; }
  step(obs: Float32Array): Float32Array {
    const horizB = obs[9], pocketB = obs[10], horizT = obs[11], partsNorm = obs[13], lifted = obs[17] > 0.5;
    const eeZ = obs[14] * 0.16 + 0.34;
    if (this.st === 'approach') { if (pocketB > 0.58) { this.st = 'grab'; this.grabSteps = 0; } }
    else if (this.st === 'grab') { this.grabSteps++; if (this.grabSteps > 55 && partsNorm >= 0.33) this.st = 'lift'; else if (this.grabSteps > 140 && partsNorm < 0.17) this.st = 'approach'; }
    else if (this.st === 'lift') { if (lifted || eeZ > 0.445) this.st = 'transport'; }
    else if (this.st === 'transport') { if (horizT > 0.62) this.st = 'release'; }
    if (this.st === 'approach') this.out.set([0, 0, horizB > 0.55 ? -0.35 : 0.38, -1.0, 0, -0.88, -0.25, -0.20]);
    else if (this.st === 'grab') this.out.set([0, 0, -0.38, -1.0, 0, 0.94, 0.40, 0.65]);
    else if (this.st === 'lift') this.out.set([0, 0, 0.92, -0.85, 0, 0.98, 0.44, 0.74]);
    else if (this.st === 'transport') this.out.set([0, 0, 0.55, 1.0, 0, 0.98, 0.44, 0.74]);
    else this.out.set([0, 0, -0.05, 1.0, 0, -0.92, -0.30, -0.25]);
    return this.out;
  }
}

class HeavyGpuBridge {
  private proc: ReturnType<typeof spawn>;
  private rl: readline.Interface;
  private queue: ((val: number[][]) => void)[] = [];
  private readyResolve!: () => void;
  public ready: Promise<void>;
  constructor() {
    this.ready = new Promise((res) => { this.readyResolve = res; });
    this.proc = spawn(PY_EXE, [SERVER_PY], { stdio: ['pipe', 'pipe', 'inherit'] });
    this.rl = readline.createInterface({ input: this.proc.stdout! });
    this.rl.on('line', (line) => {
      const msg = JSON.parse(line);
      if (msg.ready) { this.readyResolve(); return; }
      const fn = this.queue.shift();
      if (fn) fn(msg.chunk);
    });
  }
  predict(task: 'baseball' | 'bin_sorting', model: 'act_tf' | 'diffusion1d', hist: number[][]): Promise<number[][]> {
    return new Promise((res) => {
      this.queue.push(res);
      this.proc.stdin!.write(JSON.stringify({ cmd: 'predict', task, model, hist }) + '\n');
    });
  }
  close() {
    try { this.proc.stdin!.write(JSON.stringify({ cmd: 'quit' }) + '\n'); } catch {}
    this.rl.close();
    this.proc.kill();
  }
}

class ChunkedGenerativePolicy implements ReadoutPolicy {
  private hist: number[][] = [];
  private activeChunk: number[][] = [];
  private activeIdx = 0;
  private pending: { deliverAt: number; chunk: number[][] } | null = null;
  private stepCount = 0;
  private nextQueryStep = 0;
  private readonly out = new Float32Array(8);
  constructor(
    private bridge: HeavyGpuBridge,
    private task: 'baseball' | 'bin_sorting',
    private model: 'act_tf' | 'diffusion1d',
    private histLen: number,
    private execHorizon = 8,
    private delaySteps = 0 // real wall-clock inference lag in 2 ms ticks (0 = idealized, 2 = 4 ms ACT, 7 = 14 ms Diffusion)
  ) {}
  reset() {
    this.hist = [];
    this.activeChunk = [];
    this.activeIdx = 0;
    this.pending = null;
    this.stepCount = 0;
    this.nextQueryStep = 0;
    this.out.fill(0);
  }
  async step(obs: Float32Array): Promise<Float32Array> {
    const arr = Array.from(obs);
    this.hist.push(arr);
    if (this.hist.length > this.histLen) this.hist.shift();

    // Launch asynchronous inference query every execHorizon ticks
    if (this.stepCount >= this.nextQueryStep && this.pending === null) {
      const padded = [...this.hist];
      while (padded.length < this.histLen) padded.unshift(padded[0]);
      const chunk = await this.bridge.predict(this.task, this.model, padded);
      if (this.delaySteps <= 0) {
        this.activeChunk = chunk;
        this.activeIdx = 0;
      } else {
        this.pending = { deliverAt: this.stepCount + this.delaySteps, chunk };
      }
      this.nextQueryStep = this.stepCount + Math.max(this.execHorizon, this.delaySteps);
    }

    // Deliver completed inference chunk once real wall-clock inference time has elapsed
    if (this.pending && this.stepCount >= this.pending.deliverAt) {
      this.activeChunk = this.pending.chunk;
      this.activeIdx = 0;
      this.pending = null;
    }

    if (this.activeChunk.length > 0) {
      const row = this.activeChunk[Math.min(this.activeIdx, this.activeChunk.length - 1)];
      this.activeIdx++;
      for (let i = 0; i < 8; i++) this.out[i] = row[i];
    } else {
      // Neutral open-hand hover before first inference completes
      this.out.set(this.task === 'baseball' ? [0, 0, 0, 0, -0.25, -0.8, 0, 0] : [0, 0, 0.35, -1.0, 0, -0.8, 0, 0]);
    }
    this.stepCount++;
    return this.out;
  }
}

// ============================================================================
// Task 1 & Task 2 Unified Rollout (Supports Latency Delay + Severe DR + Speed/Spin Tiers!)
// ============================================================================
interface Task1Config {
  seed: number;
  vxRange?: [number, number];
  spinMax?: number;
  noise?: PerceptionNoiseConfig;
  severeDR?: boolean;
  delayMs?: number;
}

async function runTask1Episode(
  engine: MujocoEngine,
  sc: BaseballCatchScenario,
  policy: ReadoutPolicy,
  cfg: Task1Config
): Promise<{ success: boolean; energyJ: number }> {
  const rng = new SeededRNG(cfg.seed * 193 + 11);
  const spinMax = cfg.spinMax ?? 1.1;
  const spin = Number((rng.range(-spinMax, spinMax)).toFixed(3));
  const usePrior = cfg.seed % 10 !== 1 && cfg.seed % 10 !== 6; // 80% post-adaptation prior, 20% blind
  const spinEst = usePrior ? spin * 0.95 : 0;
  const dist: DisturbanceParams = { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 };
  setPerceptionNoiseSeed(cfg.seed * 31 + 7);
  sc.reset(engine, cfg.seed, dist, usePrior ? 2 : 1);

  // Override ball launch velocity if testing high-speed Tiers 2..5
  if (cfg.vxRange) {
    const ballQ = engine.getJointQposAdr('baseball_free');
    const ballD = engine.getJointDofAdr('baseball_free');
    const [vLo, vHi] = cfg.vxRange;
    const vx = -rng.range(vLo, vHi);
    const lx = engine.data!.qpos[ballQ], ly = engine.data!.qpos[ballQ + 1], lz = engine.data!.qpos[ballQ + 2];
    const tNom = (0.58 - lx) / vx;
    const targetY = rng.range(-0.29, 0.29);
    const targetZ = 0.72 + rng.range(-0.15, 0.15);
    const spinDriftY = 0.5 * spin * tNom * tNom;
    engine.data!.qvel[ballD] = vx;
    engine.data!.qvel[ballD + 1] = (targetY - ly - spinDriftY) / tNom;
    engine.data!.qvel[ballD + 2] = (targetZ - lz + 0.5 * 9.81 * tNom * tNom) / tNom;
    engine.forward();
  }

  // Optional Severe All-Geom DR (+40% mass, 0.65x all frictions, 0.85x gain, 15 mm noise)
  const ballBodyId = engine.getBodyId('baseball');
  const origMass = cfg.severeDR ? engine.model!.body_mass[ballBodyId] : 0;
  const origIn = cfg.severeDR ? [engine.model!.body_inertia[ballBodyId*3], engine.model!.body_inertia[ballBodyId*3+1], engine.model!.body_inertia[ballBodyId*3+2]] : null;
  const origFric = cfg.severeDR ? Float64Array.from(engine.model!.geom_friction) : null;
  if (cfg.severeDR && engine.model && engine.data) {
    const sq = Float64Array.from(engine.data.qpos), sv = Float64Array.from(engine.data.qvel);
    engine.model.body_mass[ballBodyId] *= 1.40;
    for (let k = 0; k < 3; k++) engine.model.body_inertia[ballBodyId * 3 + k] *= 1.40;
    engine.mj.mj_setConst(engine.model, engine.data);
    engine.data.qpos.set(sq); engine.data.qvel.set(sv);
    for (let gi = 0; gi < engine.model.ngeom * 3; gi++) engine.model.geom_friction[gi] *= 0.65;
    engine.forward();
  }

  policy.reset();
  const obsBuf = new Float32Array(18);
  const torqueBuf = new Float64Array(6);
  const noise: PerceptionNoiseConfig | undefined = cfg.severeDR ? { posStdM: 0.015, velStdMs: 0.15 } : cfg.noise;
  const delayMs = cfg.delayMs ?? 0;
  const delayS = delayMs / 1000;
  const cmdQ: { tRel: number; o: Float32Array; projY: number; projZ: number }[] = [];
  let activeCmd: typeof cmdQ[number] | null = null;
  let nextQueryT = 0;
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;

  for (let s = 0; s < maxSteps; s++) {
    const obs = sc.getObservation(engine);
    let action;
    if (delayMs <= 0) {
      const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf, noise);
      const o = await policy.step(obsBuf, engine.dt);
      action = decodeBaseballMotorReadout(obs, o, GAINS, spinEst, torqueBuf, { projY: enc.projY, projZ: enc.projZ });
    } else {
      const t = obs.simTime;
      if (t >= nextQueryT - 1e-9) {
        nextQueryT = t + Math.max(engine.dt, delayS);
        const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf, noise);
        const o = await policy.step(obsBuf, engine.dt);
        cmdQ.push({ tRel: t + delayS, o: Float32Array.from(o), projY: enc.projY, projZ: enc.projZ });
      }
      while (cmdQ.length > 0 && cmdQ[0].tRel <= t + 1e-9) activeCmd = cmdQ.shift()!;
      const cmd = activeCmd ?? { o: new Float32Array([0, 0, 0, 0, -0.25, -0.8, 0, 0]), projY: 0, projZ: 0.72 };
      action = decodeBaseballMotorReadout(obs, cmd.o, GAINS, spinEst, torqueBuf, { projY: cmd.projY, projZ: cmd.projZ });
    }
    if (cfg.severeDR) {
      for (let i = 0; i < 6; i++) action.torques[i] = obs.qfrcBias[i] + (action.torques[i] - obs.qfrcBias[i]) * 0.85;
      for (let i = 0; i < 15; i++) action.handTorques[i] = obs.handQfrcBias[i] + (action.handTorques[i] - obs.handQfrcBias[i]) * 0.85;
    }
    sc.beforeStep(engine, action);
    engine.step();
    sc.afterStep(engine, action);
    if (sc.isDone(engine)) break;
  }

  const ev = sc.evaluateTrial(engine);
  if (cfg.severeDR && engine.model && origIn && origFric) {
    engine.model.body_mass[ballBodyId] = origMass;
    for (let k = 0; k < 3; k++) engine.model.body_inertia[ballBodyId * 3 + k] = origIn[k];
    engine.mj.mj_setConst(engine.model, engine.data!);
    engine.model.geom_friction.set(origFric);
  }
  return { success: ev.success, energyJ: Number(engine.metrics.mechanicalEnergyJ.toFixed(2)) };
}

async function runTask2NominalOrDREpisode(
  engine: MujocoEngine,
  sc: BinPickAndPlaceScenario,
  policy: ReadoutPolicy,
  seed: number,
  opts: { severeDR?: boolean; delayMs?: number } = {}
): Promise<{ success: boolean; energyJ: number }> {
  setPerceptionNoiseSeed(seed * 31 + 7);
  sc.reset(engine, seed, { ...DEFAULT_DISTURBANCE }, 1);
  const ballBodyId = engine.getBodyId('blue_ball');
  const origMass = opts.severeDR ? engine.model!.body_mass[ballBodyId] : 0;
  const origIn = opts.severeDR ? [engine.model!.body_inertia[ballBodyId*3], engine.model!.body_inertia[ballBodyId*3+1], engine.model!.body_inertia[ballBodyId*3+2]] : null;
  const origFric = opts.severeDR ? Float64Array.from(engine.model!.geom_friction) : null;
  if (opts.severeDR && engine.model && engine.data) {
    const sq = Float64Array.from(engine.data.qpos), sv = Float64Array.from(engine.data.qvel);
    engine.model.body_mass[ballBodyId] *= 1.40;
    for (let k = 0; k < 3; k++) engine.model.body_inertia[ballBodyId * 3 + k] *= 1.40;
    engine.mj.mj_setConst(engine.model, engine.data);
    engine.data.qpos.set(sq); engine.data.qvel.set(sv);
    for (let gi = 0; gi < engine.model.ngeom * 3; gi++) engine.model.geom_friction[gi] *= 0.65;
    engine.forward();
  }

  policy.reset();
  const obsBuf = new Float32Array(18);
  const torqueBuf = new Float64Array(6);
  const noise: PerceptionNoiseConfig | undefined = opts.severeDR ? { posStdM: 0.015, velStdMs: 0.15 } : undefined;
  const delayMs = opts.delayMs ?? 0;
  const delayS = delayMs / 1000;
  const cmdQ: { tRel: number; o: Float32Array; visBluePos: [number, number, number]; visTargetPos: [number, number, number] }[] = [];
  let activeCmd: typeof cmdQ[number] | null = null;
  let nextQueryT = 0;
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;

  for (let s = 0; s < maxSteps; s++) {
    const obs = sc.getObservation(engine);
    let action;
    if (delayMs <= 0) {
      const enc = encodeBinSortingObs(obs, obsBuf, noise);
      const o = await policy.step(obsBuf, engine.dt);
      action = decodeBinSortingMotorReadout(obs, o, GAINS, torqueBuf, enc);
    } else {
      const t = obs.simTime;
      if (t >= nextQueryT - 1e-9) {
        nextQueryT = t + Math.max(engine.dt, delayS);
        const enc = encodeBinSortingObs(obs, obsBuf, noise);
        const o = await policy.step(obsBuf, engine.dt);
        cmdQ.push({ tRel: t + delayS, o: Float32Array.from(o), visBluePos: enc.visBluePos, visTargetPos: enc.visTargetPos });
      }
      while (cmdQ.length > 0 && cmdQ[0].tRel <= t + 1e-9) activeCmd = cmdQ.shift()!;
      const cmd = activeCmd ?? { o: new Float32Array([0, 0, 0.35, -1.0, 0, -0.8, 0, 0]), visBluePos: [0.56, -0.22, 0.284] as [number,number,number], visTargetPos: [0.56, 0.24, 0.36] as [number,number,number] };
      action = decodeBinSortingMotorReadout(obs, cmd.o, GAINS, torqueBuf, { visBluePos: cmd.visBluePos, visTargetPos: cmd.visTargetPos });
    }
    if (opts.severeDR) {
      for (let i = 0; i < 6; i++) action.torques[i] = obs.qfrcBias[i] + (action.torques[i] - obs.qfrcBias[i]) * 0.85;
      for (let i = 0; i < 15; i++) action.handTorques[i] = obs.handQfrcBias[i] + (action.handTorques[i] - obs.handQfrcBias[i]) * 0.85;
    }
    sc.beforeStep(engine, action);
    engine.step();
    sc.afterStep(engine, action);
    if (sc.isDone(engine)) break;
  }

  const ev = sc.evaluateTrial(engine);
  if (opts.severeDR && engine.model && origIn && origFric) {
    engine.model.body_mass[ballBodyId] = origMass;
    for (let k = 0; k < 3; k++) engine.model.body_inertia[ballBodyId * 3 + k] = origIn[k];
    engine.mj.mj_setConst(engine.model, engine.data!);
    engine.model.geom_friction.set(origFric);
  }
  return { success: ev.success, energyJ: Number(engine.metrics.mechanicalEnergyJ.toFixed(2)) };
}

// ============================================================================
// Task 4B: Variable Clutter K in {2,4,6,8,10} — Single-Shot & Bin-C Decluttering
// ============================================================================
function isInsideBin(pos: [number, number, number], center: [number, number, number], half = 0.142): boolean {
  return Math.abs(pos[0] - center[0]) <= half && Math.abs(pos[1] - center[1]) <= half && pos[2] >= center[2] + 0.01 && pos[2] <= center[2] + 0.14;
}

function setupClutterScene(engine: MujocoEngine, K: number, seed: number, includeAuxBinC: boolean) {
  const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: K, includeAuxBinC });
  engine.loadXml(xml, `bin_clutter_k${K}_c${includeAuxBinC ? 1 : 0}.xml`);
  engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0.0, 0.0]);
  engine.setHandQpos([-0.30, -0.44, -0.14, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06]);

  const blueAdr = engine.getJointQposAdr('blue_ball_free');
  const blueDof = engine.getJointDofAdr('blue_ball_free');
  const redAdrs = Array.from({ length: K }, (_, i) => engine.getJointQposAdr(`red_ball_${i + 1}_free`));
  const redDofs = Array.from({ length: K }, (_, i) => engine.getJointDofAdr(`red_ball_${i + 1}_free`));

  // Non-overlapping random packing inside 30x30 cm Bin A (ball diameter = 7.4 cm)
  const rng = new SeededRNG(seed * 613 + K * 997 + 41);
  const ballZ = BIN_A[2] + 0.044;
  const minSep = K <= 2 ? 0.115 : K <= 4 ? 0.088 : K <= 6 ? 0.080 : K <= 8 ? 0.077 : 0.0755;
  const pts: [number, number][] = [];
  const bx = BIN_A[0] + rng.range(-0.072, 0.072);
  const by = BIN_A[1] + rng.range(-0.072, 0.072);
  pts.push([bx, by]);

  for (let i = 0; i < K; i++) {
    let placed: [number, number] | null = null;
    for (let att = 0; att < 300; att++) {
      const rx = BIN_A[0] + rng.range(-0.104, 0.104);
      const ry = BIN_A[1] + rng.range(-0.104, 0.104);
      if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= minSep)) {
        placed = [rx, ry];
        break;
      }
    }
    if (!placed) {
      // Deterministic hexagonal fallback inside Bin A avoiding all placed centers
      outer: for (let gx = -0.102; gx <= 0.102; gx += 0.024) {
        for (let gy = -0.102; gy <= 0.102; gy += 0.024) {
          const rx = BIN_A[0] + gx, ry = BIN_A[1] + gy;
          if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= 0.0745)) {
            placed = [rx, ry];
            break outer;
          }
        }
      }
    }
    pts.push(placed ?? [BIN_A[0] + rng.range(-0.10, 0.10), BIN_A[1] + rng.range(-0.10, 0.10)]);
  }

  const setBall = (adr: number, x: number, y: number) => {
    const d = engine.data!;
    d.qpos[adr] = x; d.qpos[adr + 1] = y; d.qpos[adr + 2] = ballZ;
    d.qpos[adr + 3] = 1; d.qpos[adr + 4] = 0; d.qpos[adr + 5] = 0; d.qpos[adr + 6] = 0;
  };
  setBall(blueAdr, pts[0][0], pts[0][1]);
  for (let i = 0; i < K; i++) setBall(redAdrs[i], pts[i + 1][0], pts[i + 1][1]);
  engine.forward();
  engine.resetMetrics();
  return { blueAdr, blueDof, redAdrs, redDofs };
}

function makeBinObs(engine: MujocoEngine, objAdr: number, objDof: number, goalBin: [number, number, number], otherAdrs: number[]): AgentObservation {
  const { q, qd, qfrcBias } = engine.getArmState();
  const { handQ, handQd, handQfrcBias } = engine.getHandState();
  const eePos = engine.getEndEffectorPos();
  const eeMat = engine.getEndEffectorMat();
  const { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
  const d = engine.data!;
  const objPos: [number, number, number] = [d.qpos[objAdr], d.qpos[objAdr + 1], d.qpos[objAdr + 2]];
  const objVel: [number, number, number] = [d.qvel[objDof], d.qvel[objDof + 1], d.qvel[objDof + 2]];
  let nearOther: [number, number, number] = [0.50, -0.16, 0.284];
  let bestD = Infinity;
  for (const adr of otherAdrs) {
    const px = d.qpos[adr], py = d.qpos[adr + 1], pz = d.qpos[adr + 2];
    const dist = Math.hypot(px - eePos[0], py - eePos[1], pz - eePos[2]);
    if (dist < bestD) { bestD = dist; nearOther = [px, py, pz]; }
  }
  const hc = engine.metrics.handContact;
  return {
    scenario: 'bin_sorting', simTime: engine.metrics.simTime, dt: engine.dt,
    q, qd, qfrcBias, handQ, handQd, handQfrcBias,
    eePos, eeVel, eeMat, jacP, jacR,
    objectPos: objPos, objectVel: objVel,
    targetPos: [goalBin[0], goalBin[1], goalBin[2] + 0.12],
    sloshAngles: [0, 0], sloshAngVels: [0, 0],
    impactForceN: hc.totalHandForceN, phase: 0,
    extra: {
      redX: nearOther[0], redY: nearOther[1], redZ: nearOther[2],
      binSourceX: BIN_A[0], binSourceY: BIN_A[1],
      binTargetX: goalBin[0], binTargetY: goalBin[1], binFloorZ: goalBin[2],
      handContactN: hc.totalHandForceN, fingerPartsTouching: hc.activePartsCount
    }
  };
}

async function runClutterSingleShot(engine: MujocoEngine, policy: ReadoutPolicy, K: number, seed: number): Promise<{ success: boolean; energyJ: number; redBad: boolean }> {
  const { blueAdr, blueDof, redAdrs } = setupClutterScene(engine, K, seed, false);
  policy.reset();
  const obsBuf = new Float32Array(18);
  const torqueBuf = new Float64Array(6);
  let contacted = false, partsMask = 0, maxBlueZ = BIN_A[2] + 0.044;
  const maxSteps = Math.ceil(2.20 / engine.dt);
  for (let s = 0; s < maxSteps; s++) {
    const obs = makeBinObs(engine, blueAdr, blueDof, BIN_B, redAdrs);
    const enc = encodeBinSortingObs(obs, obsBuf);
    const o = await policy.step(obsBuf, engine.dt);
    const act = decodeBinSortingMotorReadout(obs, o, GAINS, torqueBuf, enc);
    engine.clearExternalForces();
    engine.setArmTorques(act.torques);
    engine.setHandTorques(act.handTorques);
    engine.step();
    const hc = engine.metrics.handContact;
    if (hc.totalHandForceN > 0.2 && hc.activePartsCount >= 2) { contacted = true; partsMask |= hc.activePartsMask; }
    const bz = engine.data!.qpos[blueAdr + 2];
    if (bz > maxBlueZ) maxBlueZ = bz;
  }
  const d = engine.data!;
  const bEnd: [number, number, number] = [d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]];
  let parts = 0; for (let b = 0; b < 6; b++) if ((partsMask & (1 << b)) !== 0) parts++;
  const blueInB = isInsideBin(bEnd, BIN_B, 0.142);
  const allRedInA = redAdrs.every((adr) => isInsideBin([d.qpos[adr], d.qpos[adr + 1], d.qpos[adr + 2]], BIN_A, 0.145));
  const success = contacted && parts >= 3 && maxBlueZ >= BIN_A[2] + 0.13 && blueInB && allRedInA;
  return { success, energyJ: Number(engine.metrics.mechanicalEnergyJ.toFixed(2)), redBad: !allRedInA };
}

/**
 * Regime 2: Two-Tier Hierarchical Declutter-and-Sort via Auxiliary Solid Bin C.
 * High-level coordinator (1-10 Hz) inspects noisy 3D centroids in Bin A:
 *   - While any Red sphere lies within occlusion radius r_occ = 10.5 cm of Blue (up to maxClears=3),
 *     invokes `clearPolicy` (with optional Y-mirroring for single-gene universal reuse) to place
 *     the closest obstructing Red sphere into solid Auxiliary Bin C.
 *   - Then smoothly returns above Bin A (0.35 s) and invokes `pickPolicy` to extract Blue -> Bin B.
 */
async function runClutterBinCDeclutter(
  engine: MujocoEngine,
  pickPolicy: ReadoutPolicy,
  clearPolicy: ReadoutPolicy,
  K: number,
  seed: number,
  opts: { mirrorClearY?: boolean; rOcc?: number; maxClears?: number } = {}
): Promise<{ success: boolean; redCleared: number; totalTimeS: number; energyJ: number }> {
  const { blueAdr, blueDof, redAdrs, redDofs } = setupClutterScene(engine, K, seed, true);
  const prevRedTactile = engine.includeRedTactile;
  engine.includeRedTactile = true;
  const rOcc = opts.rOcc ?? 0.108;
  const maxClears = opts.maxClears ?? 3;
  const obsBuf = new Float32Array(18);
  const torqueBuf = new Float64Array(6);

  const runHoverReturn = (durationS: number) => {
    const steps = Math.round(durationS / engine.dt);
    const hoverOut = new Float32Array([0, 0, 0.65, -1.0, 0, -0.95, -0.25, -0.20]);
    for (let s = 0; s < steps; s++) {
      const obs = makeBinObs(engine, blueAdr, blueDof, BIN_B, redAdrs);
      const act = decodeBinSortingMotorReadout(obs, hoverOut, GAINS, torqueBuf, { visBluePos: [BIN_A[0], BIN_A[1], BIN_A[2] + 0.044], visTargetPos: [BIN_B[0], BIN_B[1], BIN_B[2] + 0.12] });
      engine.clearExternalForces();
      engine.setArmTorques(act.torques);
      engine.setHandTorques(act.handTorques);
      engine.step();
    }
  };

  let redCleared = 0;
  const attempted = new Set<number>();

  for (let c = 0; c < maxClears; c++) {
    const d = engine.data!;
    const bx = d.qpos[blueAdr], by = d.qpos[blueAdr + 1];
    // Find closest obstructing Red sphere still inside Bin A
    let bestIdx = -1, bestDist = Infinity;
    for (let i = 0; i < K; i++) {
      if (attempted.has(i)) continue;
      const rx = d.qpos[redAdrs[i]], ry = d.qpos[redAdrs[i] + 1], rz = d.qpos[redAdrs[i] + 2];
      if (!isInsideBin([rx, ry, rz], BIN_A, 0.145)) continue;
      const dist = Math.hypot(rx - bx, ry - by);
      if (dist < rOcc && dist < bestDist) { bestDist = dist; bestIdx = i; }
    }
    if (bestIdx < 0) break; // Blue grasp pocket is unobstructed!
    attempted.add(bestIdx);

    // Invoke Clear-Red-to-Bin-C motor skill gene (2.00 s)
    clearPolicy.reset();
    const others = [blueAdr, ...redAdrs.filter((_, idx) => idx !== bestIdx)];
    const clearSteps = Math.round(2.00 / engine.dt);
    for (let s = 0; s < clearSteps; s++) {
      const obs = makeBinObs(engine, redAdrs[bestIdx], redDofs[bestIdx], BIN_C, others);
      const enc = encodeBinSortingObs(obs, obsBuf);
      if (opts.mirrorClearY) {
        obsBuf[1] = -obsBuf[1];
        obsBuf[4] = -obsBuf[4];
        obsBuf[7] = -obsBuf[7];
        obsBuf[15] = clamp((-0.44 - obs.eePos[1]) / 0.32, -2, 2);
      }
      const oRaw = await clearPolicy.step(obsBuf, engine.dt);
      const oUse = opts.mirrorClearY ? Float32Array.from(oRaw) : oRaw;
      if (opts.mirrorClearY) oUse[1] = -oUse[1];
      const act = decodeBinSortingMotorReadout(obs, oUse, GAINS, torqueBuf, enc);
      engine.clearExternalForces();
      engine.setArmTorques(act.torques);
      engine.setHandTorques(act.handTorques);
      engine.step();
    }
    const rPos: [number, number, number] = [d.qpos[redAdrs[bestIdx]], d.qpos[redAdrs[bestIdx] + 1], d.qpos[redAdrs[bestIdx] + 2]];
    if (isInsideBin(rPos, BIN_C, 0.140)) redCleared++;
    runHoverReturn(0.35);
  }

  // Final stage: Invoke Pick-Blue-to-Bin-B motor skill gene (2.20 s)
  pickPolicy.reset();
  let contacted = false, partsMask = 0, maxBlueZ = BIN_A[2] + 0.044;
  const pickSteps = Math.round(2.20 / engine.dt);
  for (let s = 0; s < pickSteps; s++) {
    const obs = makeBinObs(engine, blueAdr, blueDof, BIN_B, redAdrs);
    const enc = encodeBinSortingObs(obs, obsBuf);
    const o = await pickPolicy.step(obsBuf, engine.dt);
    const act = decodeBinSortingMotorReadout(obs, o, GAINS, torqueBuf, enc);
    engine.clearExternalForces();
    engine.setArmTorques(act.torques);
    engine.setHandTorques(act.handTorques);
    engine.step();
    const hc = engine.metrics.handContact;
    if (hc.totalHandForceN > 0.2 && hc.activePartsCount >= 2) { contacted = true; partsMask |= hc.activePartsMask; }
    const bz = engine.data!.qpos[blueAdr + 2];
    if (bz > maxBlueZ) maxBlueZ = bz;
  }

  const d = engine.data!;
  const bEnd: [number, number, number] = [d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]];
  let parts = 0; for (let b = 0; b < 6; b++) if ((partsMask & (1 << b)) !== 0) parts++;
  const blueInB = isInsideBin(bEnd, BIN_B, 0.142);
  // Every Red sphere must remain cleanly contained in either Bin A or Auxiliary Bin C (zero dropped or placed in Bin B!)
  const allRedContained = redAdrs.every((adr) => {
    const p: [number, number, number] = [d.qpos[adr], d.qpos[adr + 1], d.qpos[adr + 2]];
    return isInsideBin(p, BIN_A, 0.145) || isInsideBin(p, BIN_C, 0.140);
  });
  const success = contacted && parts >= 3 && maxBlueZ >= BIN_A[2] + 0.13 && blueInB && allRedContained;
  engine.includeRedTactile = prevRedTactile;
  return {
    success,
    redCleared,
    totalTimeS: Number(engine.metrics.simTime.toFixed(2)),
    energyJ: Number(engine.metrics.mechanicalEnergyJ.toFixed(2))
  };
}

// ============================================================================
// Main Orchestrator
// ============================================================================
const engine = new MujocoEngine();
await engine.init();
const bridge = new HeavyGpuBridge();
await bridge.ready;

const PART1_ONLY = process.argv.includes('--part1');
const T1_ONLY = process.argv.includes('--t1only');
const heavyMeta = JSON.parse(fs.readFileSync(path.join(PARETO_DIR, 'heavy_models_meta.json'), 'utf-8'));
const dnaBaseG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_baseball.json'), 'utf-8'));
const dnaBinG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_bin_sorting.json'), 'utf-8'));
const dnaClearPath = path.join(ROOT, 'presets', 'dna_clear_red_binC.json');
const dnaClearG: DigitalDnaGenome = (!PART1_ONLY && fs.existsSync(dnaClearPath))
  ? JSON.parse(fs.readFileSync(dnaClearPath, 'utf-8'))
  : dnaBinG;

const baseballSc = new BaseballCatchScenario();
const binSc = new BinPickAndPlaceScenario();

// Extract real measured CPU-1T latencies quantized to synchronous 500 Hz (2 ms) ceiling tick boundary:
// any inference taking (2k-2, 2k] ms misses tick k-1 and latches on tick k!
const latActT1 = Math.max(2, Math.ceil(heavyMeta.tasks.baseball.models.act_tf.lat_cpu1_ms / 2) * 2);
const latDiffT1 = Math.max(2, Math.ceil(heavyMeta.tasks.baseball.models.diffusion1d.lat_cpu1_ms / 2) * 2);
const latActT2 = Math.max(2, Math.ceil(heavyMeta.tasks.bin_sorting.models.act_tf.lat_cpu1_ms / 2) * 2);
const latDiffT2 = Math.max(2, Math.ceil(heavyMeta.tasks.bin_sorting.models.diffusion1d.lat_cpu1_ms / 2) * 2);
console.log(`[Measured CPU-1T Latencies] ACT T1=${heavyMeta.tasks.baseball.models.act_tf.lat_cpu1_ms}ms (inj ${latActT1}ms) | Diff T1=${heavyMeta.tasks.baseball.models.diffusion1d.lat_cpu1_ms}ms (inj ${latDiffT1}ms)`);

const T1_SEEDS_100 = Array.from({ length: 100 }, (_, i) => 5001 + i);
const T2_SEEDS_100 = Array.from({ length: 100 }, (_, i) => 8001 + i);

// ----------------------------------------------------------------------------
// EXP 1: Converged Heavy Baselines & Pareto Frontier (n = 100 unseen seeds)
// ----------------------------------------------------------------------------
console.log('\n=== EXP 1: CONVERGED HEAVY BASELINES & PARETO FRONTIER (n=100) ===');
const paretoModelsT1: { key: string; name: string; delayMs: number; make: () => ReadoutPolicy }[] = [
  { key: 'dna', name: 'Digital DNA (728p, 912 B W8A32)', delayMs: 0, make: () => new DnaCore(dnaBaseG) },
  { key: 'mlp256', name: 'Heavy MLP-256 (72.7K, BC)', delayMs: 0, make: () => new HeavyMlp256Core(path.join(MODEL_DIR, 'baseball_mlp256.json')) },
  { key: 'lstm128', name: 'Heavy LSTM-128 (76.8K, Seq-BC)', delayMs: 0, make: () => new HeavyLstm128Core(path.join(MODEL_DIR, 'baseball_lstm128.json')) },
  { key: 'act_0ms', name: 'ACT Transformer (3.12M, 0 ms ideal)', delayMs: 0, make: () => new ChunkedGenerativePolicy(bridge, 'baseball', 'act_tf', 8, 8, 0) },
  { key: 'act_real', name: `ACT Transformer (3.12M, ${latActT1} ms CPU)`, delayMs: 0, make: () => new ChunkedGenerativePolicy(bridge, 'baseball', 'act_tf', 8, 8, Math.round(latActT1 / 2)) },
  { key: 'diff_0ms', name: '1D-UNet Diffusion (1.74M, 0 ms ideal)', delayMs: 0, make: () => new ChunkedGenerativePolicy(bridge, 'baseball', 'diffusion1d', 4, 16, 0) },
  { key: 'diff_real', name: `1D-UNet Diffusion (1.74M, ${latDiffT1} ms CPU)`, delayMs: 0, make: () => new ChunkedGenerativePolicy(bridge, 'baseball', 'diffusion1d', 4, 16, Math.round(latDiffT1 / 2)) }
];

const paretoModelsT2: { key: string; name: string; delayMs: number; make: () => ReadoutPolicy }[] = [
  { key: 'dna', name: 'Digital DNA (728p, 912 B W8A32)', delayMs: 0, make: () => new DnaCore(dnaBinG) },
  { key: 'fsm', name: 'Classical Analytical FSM (0p)', delayMs: 0, make: () => new ClassicalFsmBinCore() },
  { key: 'mlp256', name: 'Heavy MLP-256 (72.7K, BC)', delayMs: 0, make: () => new HeavyMlp256Core(path.join(MODEL_DIR, 'bin_sorting_mlp256.json')) },
  { key: 'lstm128', name: 'Heavy LSTM-128 (76.8K, Seq-BC)', delayMs: 0, make: () => new HeavyLstm128Core(path.join(MODEL_DIR, 'bin_sorting_lstm128.json')) },
  { key: 'act_0ms', name: 'ACT Transformer (3.12M, 0 ms ideal)', delayMs: 0, make: () => new ChunkedGenerativePolicy(bridge, 'bin_sorting', 'act_tf', 8, 8, 0) },
  { key: 'act_real', name: `ACT Transformer (3.12M, ${latActT2} ms CPU)`, delayMs: 0, make: () => new ChunkedGenerativePolicy(bridge, 'bin_sorting', 'act_tf', 8, 8, Math.round(latActT2 / 2)) },
  { key: 'diff_0ms', name: '1D-UNet Diffusion (1.74M, 0 ms ideal)', delayMs: 0, make: () => new ChunkedGenerativePolicy(bridge, 'bin_sorting', 'diffusion1d', 4, 16, 0) },
  { key: 'diff_real', name: `1D-UNet Diffusion (1.74M, ${latDiffT2} ms CPU)`, delayMs: 0, make: () => new ChunkedGenerativePolicy(bridge, 'bin_sorting', 'diffusion1d', 4, 16, Math.round(latDiffT2 / 2)) }
];

const paretoT1: Record<string, any> = {};
const dnaT1NomPass: boolean[] = [];
const dnaT1DrPass: boolean[] = [];

for (const m of paretoModelsT1) {
  const pol = m.make();
  const nomPass: boolean[] = [], drPass: boolean[] = [];
  let nomE = 0, drE = 0;
  for (const s of T1_SEEDS_100) {
    const rN = await runTask1Episode(engine, baseballSc, pol, { seed: s, delayMs: m.delayMs });
    nomPass.push(rN.success); nomE += rN.energyJ;
    const rD = await runTask1Episode(engine, baseballSc, pol, { seed: s, severeDR: true, delayMs: m.delayMs });
    drPass.push(rD.success); drE += rD.energyJ;
  }
  const nOk = nomPass.filter(Boolean).length, dOk = drPass.filter(Boolean).length;
  if (m.key === 'dna') { dnaT1NomPass.push(...nomPass); dnaT1DrPass.push(...drPass); }
  paretoT1[m.key] = {
    name: m.name, delayMs: m.delayMs,
    nomOk: nOk, nomPct: nOk, nomCI: wilsonCI(nOk, 100), nomE: Number((nomE / 100).toFixed(2)),
    drOk: dOk, drPct: dOk, drCI: wilsonCI(dOk, 100), drE: Number((drE / 100).toFixed(2)),
    mcnemarNomVsDna: m.key === 'dna' ? 1.0 : exactMcNemarP(dnaT1NomPass, nomPass),
    mcnemarDrVsDna: m.key === 'dna' ? 1.0 : exactMcNemarP(dnaT1DrPass, drPass)
  };
  console.log(`  [T1 Pareto n=100] ${m.name}: Nom=${nOk}% (E=${(nomE/100).toFixed(1)}J) | SevDR=${dOk}% (E=${(drE/100).toFixed(1)}J)`);
}

const paretoT2: Record<string, any> = {};
const dnaT2NomPass: boolean[] = [];
const dnaT2DrPass: boolean[] = [];

if (!T1_ONLY) for (const m of paretoModelsT2) {
  const pol = m.make();
  const nomPass: boolean[] = [], drPass: boolean[] = [];
  let nomE = 0, drE = 0;
  for (const s of T2_SEEDS_100) {
    const rN = await runTask2NominalOrDREpisode(engine, binSc, pol, s, { delayMs: m.delayMs });
    nomPass.push(rN.success); nomE += rN.energyJ;
    const rD = await runTask2NominalOrDREpisode(engine, binSc, pol, s, { severeDR: true, delayMs: m.delayMs });
    drPass.push(rD.success); drE += rD.energyJ;
  }
  const nOk = nomPass.filter(Boolean).length, dOk = drPass.filter(Boolean).length;
  if (m.key === 'dna') { dnaT2NomPass.push(...nomPass); dnaT2DrPass.push(...drPass); }
  paretoT2[m.key] = {
    name: m.name, delayMs: m.delayMs,
    nomOk: nOk, nomPct: nOk, nomCI: wilsonCI(nOk, 100), nomE: Number((nomE / 100).toFixed(2)),
    drOk: dOk, drPct: dOk, drCI: wilsonCI(dOk, 100), drE: Number((drE / 100).toFixed(2)),
    mcnemarNomVsDna: m.key === 'dna' ? 1.0 : exactMcNemarP(dnaT2NomPass, nomPass),
    mcnemarDrVsDna: m.key === 'dna' ? 1.0 : exactMcNemarP(dnaT2DrPass, drPass)
  };
  console.log(`  [T2 Pareto n=100] ${m.name}: Nom=${nOk}% (E=${(nomE/100).toFixed(1)}J) | SevDR=${dOk}% (E=${(drE/100).toFixed(1)}J)`);
}

// ----------------------------------------------------------------------------
// EXP 2: Task 1 Progressive 5-Tier Dynamic Stress Scaling (n = 100 per tier)
// ----------------------------------------------------------------------------
console.log('\n=== EXP 2: TASK 1 5-TIER DYNAMIC STRESS SCALING (n=100/tier) ===');
const TIERS = [
  { tier: 1, label: 'Tier 1 (Nominal)', vxRange: [1.66, 2.30] as [number, number], spinMax: 1.1, noise: { posStdM: 0.000, velStdMs: 0.00 } },
  { tier: 2, label: 'Tier 2 (Fast Curve)', vxRange: [2.30, 3.00] as [number, number], spinMax: 1.8, noise: { posStdM: 0.008, velStdMs: 0.08 } },
  { tier: 3, label: 'Tier 3 (High-Speed)', vxRange: [3.00, 3.60] as [number, number], spinMax: 2.4, noise: { posStdM: 0.012, velStdMs: 0.12 } },
  { tier: 4, label: 'Tier 4 (Extreme)', vxRange: [3.60, 4.20] as [number, number], spinMax: 3.0, noise: { posStdM: 0.018, velStdMs: 0.18 } },
  { tier: 5, label: 'Tier 5 (Limit)', vxRange: [4.20, 4.80] as [number, number], spinMax: 3.5, noise: { posStdM: 0.025, velStdMs: 0.25 } }
];
const task1Scaling: any[] = [];
for (const tr of TIERS) {
  const row: Record<string, any> = { tier: tr.tier, label: tr.label };
  for (const m of paretoModelsT1) {
    const pol = m.make();
    let ok = 0, eSum = 0;
    for (const s of T1_SEEDS_100) {
      const r = await runTask1Episode(engine, baseballSc, pol, {
        seed: s + tr.tier * 1000, vxRange: tr.vxRange, spinMax: tr.spinMax, noise: tr.noise, delayMs: m.delayMs
      });
      if (r.success) ok++;
      eSum += r.energyJ;
    }
    row[m.key] = { ok, pct: ok, ci: wilsonCI(ok, 100), meanE: Number((eSum / 100).toFixed(2)) };
  }
  task1Scaling.push(row);
  console.log(`  [${tr.label}] DNA=${row.dna.pct}% | MLP256=${row.mlp256.pct}% | LSTM128=${row.lstm128.pct}% | ACT(0ms)=${row.act_0ms.pct}% | ACT(CPU)=${row.act_real.pct}% | Diff(0ms)=${row.diff_0ms.pct}% | Diff(CPU)=${row.diff_real.pct}%`);
}

// ----------------------------------------------------------------------------
// EXP 3: Task 2 High-Density Clutter Scaling (K in {2,4,6,8,10})
//   Regime 1: Single-Shot Direct Extraction (n = 100 seeds/K)
//   Regime 2: Interactive Decluttering via Auxiliary Bin C (n = 60 seeds/K)
// ----------------------------------------------------------------------------
console.log('\n=== EXP 3: TASK 2 CLUTTER SCALING K={2,4,6,8,10} (SINGLE-SHOT & BIN-C DECLUTTERING) ===');
const KS = [2, 4, 6, 8, 10];
const CLUTTER_SEEDS_100 = Array.from({ length: 100 }, (_, i) => 8001 + i);
const CLUTTER_SEEDS_60 = Array.from({ length: 60 }, (_, i) => 8001 + i);

const clutterSingleShot: any[] = [];
const clutterBinC: any[] = [];

const ssPolicies: { key: string; make: () => ReadoutPolicy }[] = [
  { key: 'dna', make: () => new DnaCore(dnaBinG) },
  { key: 'mlp256', make: () => new HeavyMlp256Core(path.join(MODEL_DIR, 'bin_sorting_mlp256.json')) },
  { key: 'lstm128', make: () => new HeavyLstm128Core(path.join(MODEL_DIR, 'bin_sorting_lstm128.json')) },
  { key: 'act_0ms', make: () => new ChunkedGenerativePolicy(bridge, 'bin_sorting', 'act_tf', 8, 8, 0) },
  { key: 'diff_0ms', make: () => new ChunkedGenerativePolicy(bridge, 'bin_sorting', 'diffusion1d', 4, 16, 0) },
  { key: 'fsm', make: () => new ClassicalFsmBinCore() }
];

if (!T1_ONLY) for (const K of KS) {
  const ssRow: Record<string, any> = { K };
  const dnaSSPass60: boolean[] = [];
  for (const sp of ssPolicies) {
    const pol = sp.make();
    let ok = 0, eSum = 0, redBadCnt = 0;
    for (let idx = 0; idx < CLUTTER_SEEDS_100.length; idx++) {
      const r = await runClutterSingleShot(engine, pol, K, CLUTTER_SEEDS_100[idx]);
      if (r.success) ok++;
      if (r.redBad) redBadCnt++;
      eSum += r.energyJ;
      if (sp.key === 'dna' && idx < 60) dnaSSPass60.push(r.success);
    }
    ssRow[sp.key] = { ok, n: 100, pct: ok, ci: wilsonCI(ok, 100), meanE: Number((eSum / 100).toFixed(2)), redDisturbPct: redBadCnt };
  }
  clutterSingleShot.push(ssRow);
  console.log(`  [Single-Shot K=${K}, n=100] DNA=${ssRow.dna.pct}% | MLP256=${ssRow.mlp256.pct}% | LSTM128=${ssRow.lstm128.pct}% | ACT=${ssRow.act_0ms.pct}% | Diff=${ssRow.diff_0ms.pct}% | FSM=${ssRow.fsm.pct}%`);

  if (PART1_ONLY) continue;

  // Regime 2: Bin-C Interactive Decluttering (n=60 seeds per K)
  const dcRow: Record<string, any> = { K };
  const declutterVariants: { key: string; flashB: number; mirrorClearY: boolean; makePick: () => ReadoutPolicy; makeClear: () => ReadoutPolicy }[] = [
    { key: 'dna_1gene_912B', flashB: 912, mirrorClearY: true, makePick: () => new DnaCore(dnaBinG), makeClear: () => new DnaCore(dnaBinG) },
    { key: 'dna_2gene_1824B', flashB: 1824, mirrorClearY: false, makePick: () => new DnaCore(dnaBinG), makeClear: () => new DnaCore(dnaClearG) },
    { key: 'mlp256_binC', flashB: 290848, mirrorClearY: true, makePick: () => new HeavyMlp256Core(path.join(MODEL_DIR, 'bin_sorting_mlp256.json')), makeClear: () => new HeavyMlp256Core(path.join(MODEL_DIR, 'bin_sorting_mlp256.json')) },
    { key: 'lstm128_binC', flashB: 307232, mirrorClearY: true, makePick: () => new HeavyLstm128Core(path.join(MODEL_DIR, 'bin_sorting_lstm128.json')), makeClear: () => new HeavyLstm128Core(path.join(MODEL_DIR, 'bin_sorting_lstm128.json')) },
    { key: 'act_binC', flashB: 10800000, mirrorClearY: true, makePick: () => new ChunkedGenerativePolicy(bridge, 'bin_sorting', 'act_tf', 8, 8), makeClear: () => new ChunkedGenerativePolicy(bridge, 'bin_sorting', 'act_tf', 8, 8) }
  ];

  for (const dv of declutterVariants) {
    const pPick = dv.makePick();
    const pClear = dv.makeClear();
    const passVec: boolean[] = [];
    let ok = 0, clearedSum = 0, timeSum = 0, eSum = 0;
    for (const s of CLUTTER_SEEDS_60) {
      const r = await runClutterBinCDeclutter(engine, pPick, pClear, K, s, { mirrorClearY: dv.mirrorClearY });
      passVec.push(r.success);
      if (r.success) ok++;
      clearedSum += r.redCleared;
      timeSum += r.totalTimeS;
      eSum += r.energyJ;
    }
    const pct = Number(((ok / 60) * 100).toFixed(1));
    dcRow[dv.key] = {
      ok, n: 60, pct, ci: wilsonCI(ok, 60),
      meanCleared: Number((clearedSum / 60).toFixed(2)),
      meanTimeS: Number((timeSum / 60).toFixed(2)),
      meanE: Number((eSum / 60).toFixed(2)),
      flashB: dv.flashB,
      mcnemarVsDnaSingleShot: exactMcNemarP(passVec, dnaSSPass60)
    };
  }
  clutterBinC.push(dcRow);
  console.log(`  [Bin-C Declutter K=${K}, n=60] DNA-1Gene(912B)=${dcRow.dna_1gene_912B.pct}% (clr=${dcRow.dna_1gene_912B.meanCleared}) | DNA-2Gene(1824B)=${dcRow.dna_2gene_1824B.pct}% (clr=${dcRow.dna_2gene_1824B.meanCleared}) | MLP256=${dcRow.mlp256_binC.pct}% | LSTM128=${dcRow.lstm128_binC.pct}% | ACT=${dcRow.act_binC.pct}%`);
}

const existingP1Path = path.join(PARETO_DIR, 'pareto_and_single_shot.json');
const existingP1 = (T1_ONLY && fs.existsSync(existingP1Path)) ? JSON.parse(fs.readFileSync(existingP1Path, 'utf-8')) : null;
const report = {
  generatedAt: new Date().toISOString(),
  heavyMeta,
  injectedCpu1TLatenciesMs: { act_T1: latActT1, diff_T1: latDiffT1, act_T2: latActT2, diff_T2: latDiffT2 },
  paretoFrontier_n100: { baseball: paretoT1, bin_sorting: T1_ONLY && existingP1 ? existingP1.paretoFrontier_n100.bin_sorting : paretoT2 },
  task1DynamicScaling_n100: task1Scaling,
  task2ClutterSingleShot_n100: T1_ONLY && existingP1 ? existingP1.task2ClutterSingleShot_n100 : clutterSingleShot,
  task2ClutterBinCDeclutter_n60: clutterBinC
};
const outFile = (PART1_ONLY || T1_ONLY) ? 'pareto_and_single_shot.json' : 'jcde_pareto_and_scaling_report.json';
fs.writeFileSync(path.join(PARETO_DIR, outFile), JSON.stringify(report, null, 2));
console.log(`\n[SAVED] ${path.join(PARETO_DIR, outFile)}`);

bridge.close();
process.exit(0);
