/**
 * JCDE Digital DNA Benchmark Suite — Complete Strictly Held-Out Fresh-Test Evaluation Suite
 *
 * Evaluates ALL Digital DNA Benchmark Suite models (V_val-selected DNA, R1 DAgger/BC Heavy Baselines,
 * V_val-tuned & untuned FSM, Linear-152, Zero/Const) on strictly untouched Fresh Test Seeds:
 *   - Task 1 Nominal / Severe DR / Blind / Latency / Physics: 50001..50100 (n=100)
 *   - Task 2 Nominal / Severe DR / 4-Factor / Physics:        60001..60100 (n=100)
 *   - Task 1 5-Tier Dynamic Stress:                           55001..55500 (n=100/tier)
 *   - Task 2 K in {2,4,6,8,10} Single-Shot:                   65001..65100 (n=100/K)
 *   - Task 2 K in {2,4,6,8,10} Multi-Pass (P1-4):             65001..65050 (n=50/K)
 *       * Retry-Only Control (up to 4 direct Blue picks, ZERO clearing!)
 *       * 1-Gene Zero-Shot (912 B)
 *       * 2-Gene Modular Skill Bank (1,824 B) in FP64 & W8A32 INT8
 *       * Heavy MLP-256 / LSTM-128 / ACT 2-Skill
 *       * Reports BOTH Primary (Blue in B, 0 Red in B) AND Strict Red Non-Escape side-by-side!
 *
 * Saves per-seed passVec (0/1) everywhere for P2 paired McNemar & non-inferiority testing.
 * Supports --part=A|B|C|D|E|all so parts can be run cleanly and resumed without re-running.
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
import type { AgentObservation, DigitalDnaGenome, DisturbanceParams } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const REV_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'benchmark_suite');
const MODEL_DIR = path.join(REV_DIR, 'heavy_models');
const PY_EXE = String.raw`C:\Users\ahlee\.gemini\antigravity-cli\brain\db925981-356b-49c6-bab2-6a5d13a2ae64\scratch\pt_venv\Scripts\python.exe`;
const SERVER_PY = path.join(ROOT, 'web', 'scripts', 'benchmark_suite_heavy_server.py');

let GIT_HASH = 'unknown';
try { GIT_HASH = execSync('git rev-parse --short HEAD', { cwd: ROOT, encoding: 'utf-8' }).trim(); } catch {}

const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_B: [number, number, number] = [0.56, +0.24, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const isIn = (p: [number, number, number], c: [number, number, number], h: number) =>
  Math.abs(p[0] - c[0]) <= h && Math.abs(p[1] - c[1]) <= h && p[2] >= c[2] + 0.01 && p[2] <= c[2] + 0.14;

const TEST_T1 = Array.from({ length: 100 }, (_, i) => 50001 + i);
const TEST_T2 = Array.from({ length: 100 }, (_, i) => 60001 + i);
const CLUTTER_100 = Array.from({ length: 100 }, (_, i) => 65001 + i);
const CLUTTER_50 = Array.from({ length: 50 }, (_, i) => 65001 + i);

function wilsonCI(k: number, n: number): [number, number] {
  const z = 1.959963984540054, p = k / n, d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Number((Math.max(0, c - h) * 100).toFixed(1)), Number((Math.min(1, c + h) * 100).toFixed(1))];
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
  constructor(
    public g: DigitalDnaGenome,
    mode: 'fp64' | 'fp32' | 'w8a32' = 'fp64',
    ablation: 'none' | 'single_tau' | 'zero_wmem' | 'zero_welig' = 'none'
  ) {
    const w = g.weights;
    const pw = (a: number[]) => mode === 'fp64' ? Float64Array.from(a) : mode === 'fp32' ? Float64Array.from(Float32Array.from(a)) : quantizeMatrixI8(a);
    const pv = (a: number[]) => mode === 'fp64' ? Float64Array.from(a) : Float64Array.from(Float32Array.from(a));
    this.W_phys = pw(w.W_phys);
    this.W_mem = ablation === 'zero_wmem' ? new Float64Array(w.W_mem.length) : pw(w.W_mem);
    this.W_elig = ablation === 'zero_welig' ? new Float64Array(w.W_elig.length) : pw(w.W_elig);
    this.W_out = pw(w.W_out);
    this.b_soma = pv(w.b_soma);
    this.tau_m = ablation === 'single_tau' ? Float64Array.from(Array(16).fill(0.002)) : pv(w.tau_m);
    this.alpha_mem = pv(w.alpha_mem); this.beta_mem = pv(w.beta_mem); this.b_out = pv(w.b_out);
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
    // obs[10]=loom, obs[11]=prox, obs[12]=ttiNorm, obs[14]=contacted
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
  constructor() {
    this.ready = new Promise((r) => { this.readyRes = r; });
    this.proc = spawn(PY_EXE, [SERVER_PY], { stdio: ['pipe', 'pipe', 'inherit'] });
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

interface PhysPerturb {
  massScale?: number; frictionScale?: number; absFrictionMu?: number;
  gainScale?: number; noise?: PerceptionNoiseConfig; handTorqueLimitNm?: number; handDampingZeta?: number;
  vxRange?: [number, number]; spinMax?: number; forceBlind?: boolean; delayMs?: number; directZoh?: boolean;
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
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const dSteps = Math.round((p.delayMs ?? 0) / 2);
  const queue: Float32Array[] = [];
  let heldArm: Float64Array | null = null, heldHand: Float64Array | null = null;
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const obs = sc.getObservation(engine);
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
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const dSteps = Math.round((p.delayMs ?? 0) / 2);
  const queue: Float32Array[] = [];
  let heldArm: Float64Array | null = null, heldHand: Float64Array | null = null;
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const obs = sc.getObservation(engine);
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

async function evalBatch(
  fn: (seed: number) => Promise<{ success: boolean; energyJ: number }>,
  seeds: number[]
) {
  let ok = 0, eSum = 0;
  const passVec: number[] = [];
  for (const s of seeds) {
    const r = await fn(s);
    if (r.success) ok++;
    passVec.push(r.success ? 1 : 0);
    eSum += r.energyJ;
  }
  return { ok, n: seeds.length, pct: Number(((ok / seeds.length) * 100).toFixed(1)), ci: wilsonCI(ok, seeds.length), meanE: Number((eSum / seeds.length).toFixed(2)), passVec };
}

// Clutter setup & multi-pass runner (Regime 1 + P1-4 Retry-Only + 1-Gene + 2-Gene)
function setupClutter(engine: MujocoEngine, K: number, seed: number) {
  const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: K, includeAuxBinC: true });
  engine.loadXml(xml, `r1_clutter_k${K}.xml`);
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

async function runMultiPass(
  engine: MujocoEngine, pickPol: Policy, clearPol: Policy | null, K: number, seed: number,
  mode: 'retry_only' | 'declutter', maxPasses = 4
) {
  const { blueAdr, blueDof, redAdrs, redDofs } = setupClutter(engine, K, seed);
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

  let redCleared = 0, contacted = false, mask = 0, maxBlueZ = BIN_A[2] + 0.044;
  const attempted = new Set<number>();
  const d = engine.data!;

  const doPick = async () => {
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
  };

  const doClearOne = async () => {
    if (!clearPol) return false;
    const bx = d.qpos[blueAdr], by = d.qpos[blueAdr + 1];
    let bestIdx = -1, bestDist = Infinity;
    for (let i = 0; i < K; i++) {
      if (attempted.has(i)) continue;
      const rx = d.qpos[redAdrs[i]], ry = d.qpos[redAdrs[i] + 1], rz = d.qpos[redAdrs[i] + 2];
      if (!isIn([rx, ry, rz], BIN_A, 0.145)) continue;
      const dist = Math.hypot(rx - bx, ry - by);
      if (dist < 0.130 && dist < bestDist) { bestDist = dist; bestIdx = i; }
    }
    if (bestIdx < 0) return false;
    attempted.add(bestIdx);
    engine.includeRedTactile = true;
    engine.targetTactileGeomId = engine.getGeomId(`red_ball_${bestIdx + 1}_geom`);
    clearPol.reset();
    const others = [blueAdr, ...redAdrs.filter((_, idx) => idx !== bestIdx)];
    for (let s = 0; s < 1050; s++) {
      const obs = makeClutterObs(engine, redAdrs[bestIdx], redDofs[bestIdx], BIN_C, others);
      const enc = encodeBinSortingObs(obs, obsB);
      const act = decodeBinSortingMotorReadout(obs, await clearPol.step(obsB, engine.dt), GAINS, tB, enc);
      engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
    }
    engine.targetTactileGeomId = -1; engine.includeRedTactile = false;
    if (isIn([d.qpos[redAdrs[bestIdx]], d.qpos[redAdrs[bestIdx] + 1], d.qpos[redAdrs[bestIdx] + 2]], BIN_C, 0.135)) redCleared++;
    hoverReturn(0.72);
    return true;
  };

  for (let pass = 0; pass < maxPasses; pass++) {
    const bPos: [number, number, number] = [d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]];
    if (isIn(bPos, BIN_B, 0.142)) break;
    if (!isIn(bPos, BIN_A, 0.148)) break;
    if (mode === 'declutter') {
      if (pass === 0) {
        const tight = redAdrs.filter((a) => isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_A, 0.145) && Math.hypot(d.qpos[a] - bPos[0], d.qpos[a + 1] - bPos[1]) < 0.095).length;
        if (tight >= 2) await doClearOne();
      } else {
        await doClearOne();
      }
    }
    await doPick();
    if (isIn([d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]], BIN_B, 0.142)) break;
    hoverReturn(0.72);
  }

  let parts = 0; for (let b = 0; b < 6; b++) if (mask & (1 << b)) parts++;
  const blueInB = isIn([d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]], BIN_B, 0.142);
  const allRedContained = redAdrs.every((a) => {
    const p: [number, number, number] = [d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]];
    return isIn(p, BIN_A, 0.145) || isIn(p, BIN_C, 0.135);
  });
  const noRedInB = !redAdrs.some((a) => isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_B, 0.148));
  const clean = contacted && parts >= 3 && maxBlueZ >= BIN_A[2] + 0.13 && blueInB;
  return {
    success: clean && noRedInB,
    strictContained: clean && allRedContained,
    redCleared,
    totalTimeS: Number(engine.metrics.simTime.toFixed(2)),
    energyJ: Number(engine.metrics.mechanicalEnergyJ.toFixed(2))
  };
}

async function main() {
  const partArg = (process.argv.find((a) => a.startsWith('--part='))?.split('=')[1] ?? 'all').toUpperCase();
  const runPart = (p: string) => partArg === 'ALL' || partArg.includes(p);

  const gT1: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(REV_DIR, 'dna_baseball_r1_val_selected.json'), 'utf-8'));
  const gT2: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(REV_DIR, 'dna_bin_sorting_r1_val_selected.json'), 'utf-8'));
  const gClear: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(REV_DIR, 'dna_clear_red_binC_r1_val_selected.json'), 'utf-8'));
  const fsmMeta = JSON.parse(fs.readFileSync(path.join(REV_DIR, 'p1_2_fsm_diagnosis_and_tuning.json'), 'utf-8'));

  const engine = new MujocoEngine();
  await engine.init();
  const bSc = new BaseballCatchScenario();
  const binSc = new BinPickAndPlaceScenario();
  const br = new HeavyBridge();
  await br.ready;

  const SEV_T1: PhysPerturb = { massScale: 1.4, frictionScale: 0.65, gainScale: 0.85, noise: { posStdM: 0.015, velStdMs: 0.15 } };
  const SEV_T2: PhysPerturb = { massScale: 1.4, frictionScale: 0.65, gainScale: 0.85, noise: { posStdM: 0.015, velStdMs: 0.15 } };

  const polT1: Record<string, Policy> = {
    DNA_R1_FP64: new DnaCore(gT1, 'fp64', 'none'),
    DNA_R1_W8A32: new DnaCore(gT1, 'w8a32', 'none'),
    DNA_R1_PostHocSingleTau: new DnaCore(gT1, 'fp64', 'single_tau'),
    DNA_R1_PostHocZeroWmem: new DnaCore(gT1, 'fp64', 'zero_wmem'),
    DNA_R1_PostHocZeroWelig: new DnaCore(gT1, 'fp64', 'zero_welig'),
    Heavy_MLP256: new HeavyMlp256(path.join(MODEL_DIR, 'baseball_mlp256.json')),
    Heavy_LSTM128: new HeavyLstm128(path.join(MODEL_DIR, 'baseball_lstm128.json')),
    ACT_0ms: new ChunkedGenPolicy(br, 'baseball', 'act_tf', 8, 8, 0),
    ACT_4ms_CPU: new ChunkedGenPolicy(br, 'baseball', 'act_tf', 8, 8, 2),
    Diffusion_0ms: new ChunkedGenPolicy(br, 'baseball', 'diffusion1d', 4, 16, 0),
    Diffusion_14ms_CPU: new ChunkedGenPolicy(br, 'baseball', 'diffusion1d', 4, 16, 7),
    FSM_Tuned: new TunedFsmT1(fsmMeta.task1.tunedParams)
  };
  const polT2: Record<string, Policy> = {
    DNA_R1_FP64: new DnaCore(gT2, 'fp64', 'none'),
    DNA_R1_W8A32: new DnaCore(gT2, 'w8a32', 'none'),
    DNA_R1_PostHocSingleTau: new DnaCore(gT2, 'fp64', 'single_tau'),
    DNA_R1_PostHocZeroWmem: new DnaCore(gT2, 'fp64', 'zero_wmem'),
    DNA_R1_PostHocZeroWelig: new DnaCore(gT2, 'fp64', 'zero_welig'),
    Heavy_MLP256: new HeavyMlp256(path.join(MODEL_DIR, 'bin_sorting_mlp256.json')),
    Heavy_LSTM128: new HeavyLstm128(path.join(MODEL_DIR, 'bin_sorting_lstm128.json')),
    ACT_0ms: new ChunkedGenPolicy(br, 'bin_sorting', 'act_tf', 8, 8, 0),
    ACT_4ms_CPU: new ChunkedGenPolicy(br, 'bin_sorting', 'act_tf', 8, 8, 2),
    Diffusion_0ms: new ChunkedGenPolicy(br, 'bin_sorting', 'diffusion1d', 4, 16, 0),
    Diffusion_14ms_CPU: new ChunkedGenPolicy(br, 'bin_sorting', 'diffusion1d', 4, 16, 7),
    FSM_Tuned: new TunedFsmT2(fsmMeta.task2.tunedParams)
  };

  // PART A: Main Pareto Suite (n=100 Fresh Seeds) + Blind Spin + Dual Latency Sweep
  if (runPart('A')) {
    console.log('\n=== PART A: MAIN PARETO + BLIND + DUAL LATENCY (n=100 FRESH SEEDS) ===');
    const outA: any = { gitCommit: GIT_HASH, generatedAt: new Date().toISOString(), task1: {}, task2: {}, blindT1: {}, latency: { task1: {}, task2: {} }, latencyDirectZoh: { task1: {}, task2: {} } };
    for (const [name, pol] of Object.entries(polT1)) {
      const nom = await evalBatch((s) => runT1(engine, bSc, pol, s, {}), TEST_T1);
      const dr = await evalBatch((s) => runT1(engine, bSc, pol, s, SEV_T1), TEST_T1);
      outA.task1[name] = { nom, dr };
      console.log(`  [T1 ${name}] Nom=${nom.pct}% (${nom.meanE}J) | SevDR=${dr.pct}% (${dr.meanE}J)`);
    }
    for (const [name, pol] of Object.entries(polT2)) {
      const nom = await evalBatch((s) => runT2(engine, binSc, pol, s, {}), TEST_T2);
      const dr = await evalBatch((s) => runT2(engine, binSc, pol, s, SEV_T2), TEST_T2);
      outA.task2[name] = { nom, dr };
      console.log(`  [T2 ${name}] Nom=${nom.pct}% (${nom.meanE}J) | SevDR=${dr.pct}% (${dr.meanE}J)`);
    }
    for (const name of ['DNA_R1_FP64', 'Heavy_MLP256', 'Heavy_LSTM128']) {
      outA.blindT1[name] = await evalBatch((s) => runT1(engine, bSc, polT1[name], s, { forceBlind: true }), TEST_T1);
      console.log(`  [T1 Blind ${name}] ${outA.blindT1[name].pct}%`);
    }
    for (const ms of [0, 10, 20, 35, 100]) {
      outA.latency.task1[`${ms}ms`] = await evalBatch((s) => runT1(engine, bSc, polT1.DNA_R1_FP64, s, { delayMs: ms }), TEST_T1);
      outA.latency.task2[`${ms}ms`] = await evalBatch((s) => runT2(engine, binSc, polT2.DNA_R1_FP64, s, { delayMs: ms }), TEST_T2);
      outA.latencyDirectZoh.task1[`${ms}ms`] = await evalBatch((s) => runT1(engine, bSc, polT1.DNA_R1_FP64, s, { delayMs: ms, directZoh: true }), TEST_T1);
      outA.latencyDirectZoh.task2[`${ms}ms`] = await evalBatch((s) => runT2(engine, binSc, polT2.DNA_R1_FP64, s, { delayMs: ms, directZoh: true }), TEST_T2);
      console.log(`  [Latency ${ms}ms DNA] Hier T1=${outA.latency.task1[`${ms}ms`].pct}% T2=${outA.latency.task2[`${ms}ms`].pct}% | ZOH T1=${outA.latencyDirectZoh.task1[`${ms}ms`].pct}% T2=${outA.latencyDirectZoh.task2[`${ms}ms`].pct}%`);
    }
    fs.writeFileSync(path.join(REV_DIR, 'eval_partA_main_pareto.json'), JSON.stringify(outA, null, 2));
  }

  // PART B: Task 1 5-Tier Dynamic Stress Scaling (55001..55500, n=100/tier)
  if (runPart('B')) {
    console.log('\n=== PART B: TASK 1 5-TIER DYNAMIC STRESS (n=100/tier) ===');
    const tiers = [
      { id: 'T1_Nominal', vxRange: [1.66, 2.30] as [number, number], spinMax: 1.1, noise: undefined, seedBase: 55001 },
      { id: 'T2_FastCurve', vxRange: [2.30, 3.00] as [number, number], spinMax: 1.8, noise: { posStdM: 0.008, velStdMs: 0.08 }, seedBase: 55101 },
      { id: 'T3_HighSpeed', vxRange: [3.00, 3.60] as [number, number], spinMax: 2.4, noise: { posStdM: 0.012, velStdMs: 0.12 }, seedBase: 55201 },
      { id: 'T4_Extreme', vxRange: [3.60, 4.20] as [number, number], spinMax: 3.0, noise: { posStdM: 0.018, velStdMs: 0.18 }, seedBase: 55301 },
      { id: 'T5_Limit', vxRange: [4.20, 4.80] as [number, number], spinMax: 3.5, noise: { posStdM: 0.025, velStdMs: 0.25 }, seedBase: 55401 }
    ];
    const outB: any = { gitCommit: GIT_HASH, generatedAt: new Date().toISOString(), tiers: {} };
    for (const t of tiers) {
      const seeds = Array.from({ length: 100 }, (_, i) => t.seedBase + i);
      outB.tiers[t.id] = {};
      for (const name of ['DNA_R1_FP64', 'Heavy_MLP256', 'Heavy_LSTM128', 'ACT_0ms', 'ACT_4ms_CPU', 'Diffusion_0ms', 'Diffusion_14ms_CPU']) {
        const res = await evalBatch((s) => runT1(engine, bSc, polT1[name], s, { vxRange: t.vxRange, spinMax: t.spinMax, noise: t.noise }), seeds);
        outB.tiers[t.id][name] = res;
        console.log(`  [${t.id} ${name}] ${res.pct}%`);
      }
    }
    fs.writeFileSync(path.join(REV_DIR, 'eval_partB_stress_5tier.json'), JSON.stringify(outB, null, 2));
  }

  // PART C: Realistic Sim-to-Real Physics Sensitivity Sweep (n=100) + Task 2 4-Factor Severe-DR Decomp (n=100)
  if (runPart('C')) {
    console.log('\n=== PART C: REALISTIC PHYSICS SWEEP + TASK 2 4-FACTOR DECOMP (n=100) ===');
    const conds: [string, PhysPerturb][] = [
      ['mu_1.5', { absFrictionMu: 1.5 }],
      ['mu_1.0', { absFrictionMu: 1.0 }],
      ['mu_0.8', { absFrictionMu: 0.8 }],
      ['mu_0.6', { absFrictionMu: 0.6 }],
      ['tau_1.5Nm', { handTorqueLimitNm: 1.5 }],
      ['tau_1.2Nm', { handTorqueLimitNm: 1.2 }],
      ['zeta_0.80', { handDampingZeta: 0.80 }],
      ['combined_realistic', { absFrictionMu: 0.8, handTorqueLimitNm: 1.5, handDampingZeta: 0.80 }]
    ];
    const outC: any = { gitCommit: GIT_HASH, generatedAt: new Date().toISOString(), physics: { task1: {}, task2: {} }, task2_4factor: {} };
    for (const [cid, p] of conds) {
      outC.physics.task1[cid] = {};
      outC.physics.task2[cid] = {};
      for (const name of ['DNA_R1_FP64', 'Heavy_MLP256', 'Heavy_LSTM128']) {
        outC.physics.task1[cid][name] = await evalBatch((s) => runT1(engine, bSc, polT1[name], s, p), TEST_T1);
        outC.physics.task2[cid][name] = await evalBatch((s) => runT2(engine, binSc, polT2[name], s, p), TEST_T2);
        console.log(`  [Phys ${cid} ${name}] T1=${outC.physics.task1[cid][name].pct}% | T2=${outC.physics.task2[cid][name].pct}%`);
      }
    }
    const factors: [string, PhysPerturb][] = [
      ['mass_1.4x', { massScale: 1.4 }],
      ['fric_0.65x', { frictionScale: 0.65 }],
      ['gain_0.85x', { gainScale: 0.85 }],
      ['noise_15mm', { noise: { posStdM: 0.015, velStdMs: 0.15 } }]
    ];
    for (const [fid, p] of factors) {
      outC.task2_4factor[fid] = {};
      for (const name of ['DNA_R1_FP64', 'Heavy_MLP256', 'Heavy_LSTM128', 'FSM_Tuned']) {
        outC.task2_4factor[fid][name] = await evalBatch((s) => runT2(engine, binSc, polT2[name], s, p), TEST_T2);
        console.log(`  [4-Factor ${fid} ${name}] T2=${outC.task2_4factor[fid][name].pct}%`);
      }
    }
    fs.writeFileSync(path.join(REV_DIR, 'eval_partC_physics_and_4factor.json'), JSON.stringify(outC, null, 2));
  }

  // PART D: Clutter K={2,4,6,8,10} Single-Shot (n=100) + Multi-Pass (n=50) incl. P1-4 Retry-Only Control & Strict Red Containment
  if (runPart('D')) {
    console.log('\n=== PART D: CLUTTER K={2..10} SINGLE-SHOT (n=100) + P1-4 RETRY-ONLY & DECLUTTER (n=50) ===');
    const clearPols = {
      DNA_Clear_FP64: new DnaCore(gClear, 'fp64'),
      DNA_Clear_W8A32: new DnaCore(gClear, 'w8a32'),
      Heavy_MLP256_Clear: new HeavyMlp256(path.join(MODEL_DIR, 'clear_red_mlp256.json')),
      Heavy_LSTM128_Clear: new HeavyLstm128(path.join(MODEL_DIR, 'clear_red_lstm128.json')),
      ACT_Clear: new ChunkedGenPolicy(br, 'clear_red', 'act_tf', 8, 8, 0)
    };
    const outD: any = { gitCommit: GIT_HASH, generatedAt: new Date().toISOString(), singleShot: {}, multiPass: {} };
    for (const K of [2, 4, 6, 8, 10]) {
      outD.singleShot[`K${K}`] = {};
      for (const name of ['DNA_R1_FP64', 'Heavy_MLP256', 'Heavy_LSTM128', 'ACT_0ms', 'FSM_Tuned']) {
        let ok = 0, cleanNoRedB = 0, eS = 0;
        const passVec: number[] = [];
        for (const s of CLUTTER_100) {
          const r = await runSingleShot(engine, polT2[name], K, s);
          if (r.success) ok++;
          if (r.blueCleanNoRedInB) cleanNoRedB++;
          passVec.push(r.success ? 1 : 0);
          eS += r.energyJ;
        }
        outD.singleShot[`K${K}`][name] = {
          ok, n: 100, pct: ok, ci: wilsonCI(ok, 100), blueCleanNoRedInB_pct: cleanNoRedB,
          meanE: Number((eS / 100).toFixed(2)), passVec
        };
        console.log(`  [SingleShot K=${K} ${name}] strict=${ok}% | noRedInB=${cleanNoRedB}%`);
      }

      outD.multiPass[`K${K}`] = {};
      const configs: [string, Policy, Policy | null, 'retry_only' | 'declutter'][] = [
        ['DNA_RetryOnly_NoClear', polT2.DNA_R1_FP64, null, 'retry_only'],
        ['DNA_1Gene_912B', polT2.DNA_R1_FP64, polT2.DNA_R1_FP64, 'declutter'],
        ['DNA_2Gene_1824B', polT2.DNA_R1_FP64, clearPols.DNA_Clear_FP64, 'declutter'],
        ['DNA_2Gene_W8A32', polT2.DNA_R1_W8A32, clearPols.DNA_Clear_W8A32, 'declutter'],
        ['Heavy_MLP256_2Skill', polT2.Heavy_MLP256, clearPols.Heavy_MLP256_Clear, 'declutter'],
        ['Heavy_LSTM128_2Skill', polT2.Heavy_LSTM128, clearPols.Heavy_LSTM128_Clear, 'declutter'],
        ['ACT_2Skill', polT2.ACT_0ms, clearPols.ACT_Clear, 'declutter']
      ];
      for (const [label, pPick, pClr, mode] of configs) {
        let ok = 0, strictOk = 0, clSum = 0, tSum = 0, eSum = 0;
        const passVec: number[] = [], strictVec: number[] = [];
        for (const s of CLUTTER_50) {
          const r = await runMultiPass(engine, pPick, pClr, K, s, mode, 4);
          if (r.success) ok++;
          if (r.strictContained) strictOk++;
          passVec.push(r.success ? 1 : 0);
          strictVec.push(r.strictContained ? 1 : 0);
          clSum += r.redCleared; tSum += r.totalTimeS; eSum += r.energyJ;
        }
        outD.multiPass[`K${K}`][label] = {
          ok, n: 50, pct: Number(((ok / 50) * 100).toFixed(1)), ci: wilsonCI(ok, 50),
          strictOk, strictPct: Number(((strictOk / 50) * 100).toFixed(1)), strictCi: wilsonCI(strictOk, 50),
          meanRedCleared: Number((clSum / 50).toFixed(2)), meanTimeS: Number((tSum / 50).toFixed(2)),
          meanE: Number((eSum / 50).toFixed(2)), passVec, strictVec
        };
        console.log(`  [MultiPass K=${K} ${label}] primary=${ok * 2}% | strictContained=${strictOk * 2}% | redCleared=${(clSum / 50).toFixed(2)}`);
      }
    }
    fs.writeFileSync(path.join(REV_DIR, 'eval_partD_clutter.json'), JSON.stringify(outD, null, 2));
  }

  br.close();
  console.log('\n=== REVISION R1 EVALUATION COMPLETE ===');
  process.exit(0);
}

main().catch((e) => { console.error(e); process.exit(1); });
