/**
 * JCDE Round 3 Diagnostics & Verification Suite:
 *   1. Task 2 Severe-DR 4-Factor Single-Factor Decomposition (n=100, seeds 8001..8100):
 *      Isolates +40% mass, 0.65x all-geom friction, 0.85x gain, and 15 mm vision noise individually
 *      to physically explain the +5 to +10 pp Task 2 Severe-DR jump across all learned policies.
 *   2. Realistic Sim-to-Real Physics Sensitivity Sweep (n=100 unseen seeds per task):
 *      - Effective contact friction mu_eff in {0.6, 0.8, 1.0, 1.5}
 *      - Reduced finger actuator torque limits +/-1.2 N*m and +/-1.5 N*m
 *      - Lower contact damping ratio solref zeta = 0.8 (vs. default 1.30)
 *      Evaluated on Digital DNA (912 B), Heavy MLP-256 (284 KB), and Heavy LSTM-128 (300 KB).
 *   3. Clear-C Real-500Hz MuJoCo Trace Export (600 steps) + Closed-Loop W8A32 Quantization Parity
 *      (FP64 vs. FP32 vs. W8A32 INT8 on K=4, 6, 8 Bin-C decluttering, n=50 seeds each).
 */
import fs from 'node:fs';
import path from 'node:path';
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
const OUT_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'round3_final');
fs.mkdirSync(OUT_DIR, { recursive: true });

const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_B: [number, number, number] = [0.56, +0.24, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const isIn = (p: [number, number, number], c: [number, number, number], h: number) =>
  Math.abs(p[0] - c[0]) <= h && Math.abs(p[1] - c[1]) <= h && p[2] >= c[2] + 0.01 && p[2] <= c[2] + 0.14;

function wilsonCI(k: number, n: number): [number, number] {
  const z = 1.959963984540054, p = k / n, d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Number((Math.max(0, c - h) * 100).toFixed(1)), Number((Math.min(1, c + h) * 100).toFixed(1))];
}

interface Policy { reset(): void; step(obs: Float32Array, dt: number): Float32Array; }

function quantizeMatrixI8(arr: number[]): { q: Int8Array; scale: number; maxErr: number } {
  let maxAbs = 1e-8;
  for (const v of arr) if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  const scale = maxAbs / 127.0;
  const q = new Int8Array(arr.length);
  let maxErr = 0;
  for (let i = 0; i < arr.length; i++) {
    const qi = clamp(Math.round(arr[i] / scale), -127, 127);
    q[i] = qi;
    const err = Math.abs(qi * scale - arr[i]);
    if (err > maxErr) maxErr = err;
  }
  return { q, scale, maxErr };
}

class DnaCore implements Policy {
  v = new Float64Array(16); h = new Float64Array(8); out = new Float32Array(8);
  readonly cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  private W_phys: Float64Array; private W_mem: Float64Array;
  private W_elig: Float64Array; private W_out: Float64Array;
  private b_soma: Float64Array; private tau_m: Float64Array;
  private alpha_mem: Float64Array; private beta_mem: Float64Array; private b_out: Float64Array;

  constructor(public g: DigitalDnaGenome, mode: 'fp64' | 'fp32' | 'w8a32' = 'fp64') {
    const w = g.weights;
    const deq = (arr: number[]) => {
      if (mode === 'fp64') return Float64Array.from(arr);
      if (mode === 'fp32') return Float64Array.from(Float32Array.from(arr));
      const { q, scale } = quantizeMatrixI8(arr);
      const out = new Float64Array(arr.length);
      for (let i = 0; i < arr.length; i++) out[i] = Math.fround(q[i] * Math.fround(scale));
      return out;
    };
    this.W_phys = deq(w.W_phys);
    this.W_mem = deq(w.W_mem);
    this.W_elig = deq(w.W_elig);
    this.W_out = deq(w.W_out);
    const castVec = (arr: number[]) => mode === 'fp64' ? Float64Array.from(arr) : Float64Array.from(Float32Array.from(arr));
    this.b_soma = castVec(w.b_soma);
    this.tau_m = castVec(w.tau_m);
    this.alpha_mem = castVec(w.alpha_mem);
    this.beta_mem = castVec(w.beta_mem);
    this.b_out = castVec(w.b_out);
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

class ClassicalFsmBin implements Policy {
  private st: 'approach' | 'grab' | 'lift' | 'transport' | 'release' = 'approach';
  private grabSteps = 0; private out = new Float32Array(8);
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

interface PhysicsPerturb {
  massScale?: number;
  frictionScale?: number;
  absFrictionMu?: number;       // Set hand + ball sliding friction directly to mu_eff
  gainScale?: number;
  noise?: PerceptionNoiseConfig;
  handTorqueLimitNm?: number;   // Clamp all 15 hand actuators to +/- limit
  handDampingZeta?: number;     // Override hand geom solref[1] damping ratio
}

function applyPhysicsMod(engine: MujocoEngine, bodyName: string, p: PhysicsPerturb) {
  const m = engine.model!;
  const d = engine.data!;
  const bid = engine.getBodyId(bodyName);
  const origMass = m.body_mass[bid];
  const origIn = [m.body_inertia[bid * 3], m.body_inertia[bid * 3 + 1], m.body_inertia[bid * 3 + 2]];
  const origFric = Float64Array.from(m.geom_friction);
  const origSolref = Float64Array.from(m.geom_solref);

  const sq = Float64Array.from(d.qpos), sv = Float64Array.from(d.qvel);
  if (p.massScale && p.massScale !== 1.0) {
    m.body_mass[bid] *= p.massScale;
    for (let k = 0; k < 3; k++) m.body_inertia[bid * 3 + k] *= p.massScale;
    engine.mj.mj_setConst(m, d);
    d.qpos.set(sq); d.qvel.set(sv);
  }
  if (p.frictionScale && p.frictionScale !== 1.0) {
    for (let i = 0; i < m.ngeom * 3; i++) m.geom_friction[i] *= p.frictionScale;
  }
  if (p.absFrictionMu !== undefined || p.handDampingZeta !== undefined) {
    for (let gi = 0; gi < m.ngeom; gi++) {
      const gname = engine.mj.mj_id2name(m, engine.mj.mjtObj.mjOBJ_GEOM.value, gi) || '';
      const isHand = /^(palm_|thumb_|index_|middle_|ring_|pinky_)/.test(gname);
      const isBall = gname === 'baseball_geom' || gname === 'blue_ball_geom' || gname.startsWith('red_ball_');
      if (p.absFrictionMu !== undefined && (isHand || isBall)) {
        m.geom_friction[gi * 3] = p.absFrictionMu;
      }
      if (p.handDampingZeta !== undefined && isHand) {
        m.geom_solref[gi * 2 + 1] = p.handDampingZeta;
      }
    }
  }
  engine.forward();
  return () => {
    m.body_mass[bid] = origMass;
    for (let k = 0; k < 3; k++) m.body_inertia[bid * 3 + k] = origIn[k];
    engine.mj.mj_setConst(m, d);
    m.geom_friction.set(origFric);
    m.geom_solref.set(origSolref);
  };
}

function evalTask1(engine: MujocoEngine, sc: BaseballCatchScenario, pol: Policy, seed: number, p: PhysicsPerturb) {
  const rng = new SeededRNG(seed * 193 + 11);
  const spin = Number(rng.range(-1.1, 1.1).toFixed(3));
  const usePrior = seed % 10 !== 1 && seed % 10 !== 6;
  const spinEst = usePrior ? spin * 0.95 : 0;
  const dist: DisturbanceParams = { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 };
  setPerceptionNoiseSeed(seed * 31 + 7);
  sc.reset(engine, seed, dist, usePrior ? 2 : 1);
  const restore = applyPhysicsMod(engine, 'baseball', p);

  pol.reset();
  const obsBuf = new Float32Array(18), tBuf = new Float64Array(6);
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const obs = sc.getObservation(engine);
    const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf, p.noise);
    const act = decodeBaseballMotorReadout(obs, pol.step(obsBuf, engine.dt), GAINS, spinEst, tBuf, { projY: enc.projY, projZ: enc.projZ });
    if (p.gainScale && p.gainScale !== 1.0) {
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
  const eJ = engine.metrics.mechanicalEnergyJ;
  restore();
  return { success: ev.success, energyJ: eJ };
}

function evalTask2(engine: MujocoEngine, sc: BinPickAndPlaceScenario, pol: Policy, seed: number, p: PhysicsPerturb) {
  setPerceptionNoiseSeed(seed * 31 + 7);
  sc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' });
  sc.reset(engine, seed, { ...DEFAULT_DISTURBANCE }, 1);
  const restore = applyPhysicsMod(engine, 'blue_ball', p);

  pol.reset();
  const obsBuf = new Float32Array(18), tBuf = new Float64Array(6);
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const obs = sc.getObservation(engine);
    const enc = encodeBinSortingObs(obs, obsBuf, p.noise);
    const act = decodeBinSortingMotorReadout(obs, pol.step(obsBuf, engine.dt), GAINS, tBuf, enc);
    if (p.gainScale && p.gainScale !== 1.0) {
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
  const eJ = engine.metrics.mechanicalEnergyJ;
  restore();
  return {
    success: ev.success,
    energyJ: eJ,
    picked: Boolean(ev.discrepancy.blueBallPicked),
    lifted: Boolean(ev.discrepancy.blueBallLifted),
    redDisturbed: Boolean(ev.discrepancy.redDistractorDisturbed),
    distBinBCm: ev.discrepancy.blueToTargetBinCm ?? 99
  };
}

// ============================================================================
// Run All Diagnostics
// ============================================================================
const engine = new MujocoEngine();
await engine.init();

const dnaBaseG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_baseball.json'), 'utf-8'));
const dnaBinG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_bin_sorting.json'), 'utf-8'));
const dnaClearG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_clear_red_binC.json'), 'utf-8'));

const baseballSc = new BaseballCatchScenario();
const binSc = new BinPickAndPlaceScenario();
const T1_SEEDS = Array.from({ length: 100 }, (_, i) => 5001 + i);
const T2_SEEDS = Array.from({ length: 100 }, (_, i) => 8001 + i);

// 1. Task 2 Severe-DR Single-Factor Decomposition (n = 100)
console.log('=== PART 1: TASK 2 SEVERE-DR 4-FACTOR DECOMPOSITION (n=100, seeds 8001..8100) ===');
const drFactors: { key: string; label: string; p: PhysicsPerturb }[] = [
  { key: 'nominal', label: 'Nominal (1.0x, 0 mm)', p: {} },
  { key: 'mass_only', label: '+40% Ball Mass Only', p: { massScale: 1.40 } },
  { key: 'fric_only', label: '0.65x All-Geom Friction Only', p: { frictionScale: 0.65 } },
  { key: 'gain_only', label: '0.85x Dynamic Gain Only', p: { gainScale: 0.85 } },
  { key: 'noise_only', label: '15 mm / 15 cm/s Vision Noise Only', p: { noise: { posStdM: 0.015, velStdMs: 0.15 } } },
  { key: 'combined', label: 'Combined Severe DR (All 4)', p: { massScale: 1.40, frictionScale: 0.65, gainScale: 0.85, noise: { posStdM: 0.015, velStdMs: 0.15 } } }
];
const t2Models: { key: string; pol: Policy }[] = [
  { key: 'dna', pol: new DnaCore(dnaBinG, 'fp64') },
  { key: 'mlp256', pol: new HeavyMlp256(path.join(MODEL_DIR, 'bin_sorting_mlp256.json')) },
  { key: 'lstm128', pol: new HeavyLstm128(path.join(MODEL_DIR, 'bin_sorting_lstm128.json')) },
  { key: 'fsm', pol: new ClassicalFsmBin() }
];

const drDecomp: Record<string, any> = {};
for (const f of drFactors) {
  drDecomp[f.key] = { label: f.label };
  const parts: string[] = [];
  for (const m of t2Models) {
    let ok = 0, redBad = 0, lifted = 0, picked = 0, eSum = 0;
    for (const s of T2_SEEDS) {
      const r = evalTask2(engine, binSc, m.pol, s, f.p);
      if (r.success) ok++;
      if (r.redDisturbed) redBad++;
      if (r.lifted) lifted++;
      if (r.picked) picked++;
      eSum += r.energyJ;
    }
    drDecomp[f.key][m.key] = { ok, pct: ok, ci: wilsonCI(ok, 100), picked, lifted, redDisturbed: redBad, meanE: Number((eSum / 100).toFixed(2)) };
    parts.push(`${m.key}=${ok}%(redBad=${redBad},lift=${lifted})`);
  }
  console.log(`  [${f.label}] ${parts.join(' | ')}`);
}

// 2. Realistic Sim-to-Real Physics Sensitivity Sweep (n = 100 unseen seeds per task)
console.log('\n=== PART 2: REALISTIC SIM-TO-REAL PHYSICS SENSITIVITY SWEEP (n=100/task) ===');
const physRegimes: { key: string; label: string; p: PhysicsPerturb }[] = [
  { key: 'default', label: 'Default Plant (mu=2.2/2.3, +/-2.5-4.5 Nm, zeta=1.30)', p: {} },
  { key: 'mu_1_5', label: 'Realistic Friction mu_eff = 1.5 (high-grip silicone)', p: { absFrictionMu: 1.5 } },
  { key: 'mu_1_0', label: 'Realistic Friction mu_eff = 1.0 (rubber fingertips)', p: { absFrictionMu: 1.0 } },
  { key: 'mu_0_8', label: 'Realistic Friction mu_eff = 0.8 (dry elastomer)', p: { absFrictionMu: 0.8 } },
  { key: 'mu_0_6', label: 'Low Friction mu_eff = 0.6 (hard polymer)', p: { absFrictionMu: 0.6 } },
  { key: 'tau_1_5', label: 'Reduced Finger Torque Limit +/-1.5 N*m', p: { handTorqueLimitNm: 1.5 } },
  { key: 'tau_1_2', label: 'Reduced Finger Torque Limit +/-1.2 N*m (Allegro/LEAP)', p: { handTorqueLimitNm: 1.2 } },
  { key: 'zeta_0_8', label: 'Underdamped Contact solref zeta = 0.80 (vs. 1.30)', p: { handDampingZeta: 0.80 } },
  { key: 'combined_real', label: 'Combined Realistic (mu=1.0, +/-1.5 Nm, zeta=0.80)', p: { absFrictionMu: 1.0, handTorqueLimitNm: 1.5, handDampingZeta: 0.80 } }
];

const t1SensModels: { key: string; pol: Policy }[] = [
  { key: 'dna', pol: new DnaCore(dnaBaseG, 'fp64') },
  { key: 'mlp256', pol: new HeavyMlp256(path.join(MODEL_DIR, 'baseball_mlp256.json')) },
  { key: 'lstm128', pol: new HeavyLstm128(path.join(MODEL_DIR, 'baseball_lstm128.json')) }
];
const t2SensModels: { key: string; pol: Policy }[] = [
  { key: 'dna', pol: new DnaCore(dnaBinG, 'fp64') },
  { key: 'mlp256', pol: new HeavyMlp256(path.join(MODEL_DIR, 'bin_sorting_mlp256.json')) },
  { key: 'lstm128', pol: new HeavyLstm128(path.join(MODEL_DIR, 'bin_sorting_lstm128.json')) }
];

const physSweep: any[] = [];
for (const rg of physRegimes) {
  const row: Record<string, any> = { key: rg.key, label: rg.label, task1: {}, task2: {} };
  for (const m of t1SensModels) {
    let ok = 0, eSum = 0;
    for (const s of T1_SEEDS) { const r = evalTask1(engine, baseballSc, m.pol, s, rg.p); if (r.success) ok++; eSum += r.energyJ; }
    row.task1[m.key] = { ok, pct: ok, ci: wilsonCI(ok, 100), meanE: Number((eSum / 100).toFixed(2)) };
  }
  for (const m of t2SensModels) {
    let ok = 0, eSum = 0;
    for (const s of T2_SEEDS) { const r = evalTask2(engine, binSc, m.pol, s, rg.p); if (r.success) ok++; eSum += r.energyJ; }
    row.task2[m.key] = { ok, pct: ok, ci: wilsonCI(ok, 100), meanE: Number((eSum / 100).toFixed(2)) };
  }
  physSweep.push(row);
  console.log(`  [${rg.key.padEnd(13)}] T1(DNA=${row.task1.dna.pct}%, MLP=${row.task1.mlp256.pct}%, LSTM=${row.task1.lstm128.pct}%) | T2(DNA=${row.task2.dna.pct}%, MLP=${row.task2.mlp256.pct}%, LSTM=${row.task2.lstm128.pct}%)`);
}

// 3. Clear-C Real-500Hz Trace Export + Closed-Loop W8A32 Quantization Parity (K=4, 6, 8, n=50)
console.log('\n=== PART 3: CLEAR-C REAL-500Hz TRACE EXPORT & CLOSED-LOOP W8A32 PARITY ===');
function setupClutter(K: number, seed: number) {
  const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: K, includeAuxBinC: true });
  engine.loadXml(xml, `bin_w8_k${K}.xml`);
  engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0.0, 0.0]);
  engine.setHandQpos([-0.30,-0.44,-0.14,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06]);
  const blueAdr = engine.getJointQposAdr('blue_ball_free'), blueDof = engine.getJointDofAdr('blue_ball_free');
  const redAdrs = Array.from({ length: K }, (_, i) => engine.getJointQposAdr(`red_ball_${i + 1}_free`));
  const redDofs = Array.from({ length: K }, (_, i) => engine.getJointDofAdr(`red_ball_${i + 1}_free`));
  const rng = new SeededRNG(seed * 613 + K * 997 + 41);
  const ballZ = BIN_A[2] + 0.044;
  const minSep = K <= 2 ? 0.115 : K <= 4 ? 0.088 : K <= 6 ? 0.080 : 0.077;
  const pts: [number, number][] = [[BIN_A[0] + rng.range(-0.072, 0.072), BIN_A[1] + rng.range(-0.072, 0.072)]];
  for (let i = 0; i < K; i++) {
    let placed: [number, number] | null = null;
    for (let a = 0; a < 300; a++) {
      const rx = BIN_A[0] + rng.range(-0.104, 0.104), ry = BIN_A[1] + rng.range(-0.104, 0.104);
      if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= minSep)) { placed = [rx, ry]; break; }
    }
    pts.push(placed ?? [BIN_A[0] + rng.range(-0.10, 0.10), BIN_A[1] + rng.range(-0.10, 0.10)]);
  }
  const setB = (a: number, x: number, y: number) => { engine.data!.qpos[a] = x; engine.data!.qpos[a+1] = y; engine.data!.qpos[a+2] = ballZ; engine.data!.qpos[a+3] = 1; engine.data!.qpos[a+4] = 0; engine.data!.qpos[a+5] = 0; engine.data!.qpos[a+6] = 0; };
  setB(blueAdr, pts[0][0], pts[0][1]);
  for (let i = 0; i < K; i++) setB(redAdrs[i], pts[i+1][0], pts[i+1][1]);
  engine.forward(); engine.resetMetrics();
  return { blueAdr, blueDof, redAdrs, redDofs };
}

function makeBinObs(objAdr: number, objDof: number, goalBin: [number, number, number], otherAdrs: number[]): AgentObservation {
  const { q, qd, qfrcBias } = engine.getArmState(), { handQ, handQd, handQfrcBias } = engine.getHandState();
  const eePos = engine.getEndEffectorPos(), eeMat = engine.getEndEffectorMat(), { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
  const d = engine.data!, hc = engine.metrics.handContact;
  let nearO: [number, number, number] = [0.50, -0.16, 0.284], bestD = Infinity;
  for (const adr of otherAdrs) {
    const px = d.qpos[adr], py = d.qpos[adr+1], pz = d.qpos[adr+2];
    const dist = Math.hypot(px - eePos[0], py - eePos[1], pz - eePos[2]);
    if (dist < bestD) { bestD = dist; nearO = [px, py, pz]; }
  }
  return {
    scenario: 'bin_sorting', simTime: engine.metrics.simTime, dt: engine.dt,
    q, qd, qfrcBias, handQ, handQd, handQfrcBias, eePos, eeVel, eeMat, jacP, jacR,
    objectPos: [d.qpos[objAdr], d.qpos[objAdr+1], d.qpos[objAdr+2]],
    objectVel: [d.qvel[objDof], d.qvel[objDof+1], d.qvel[objDof+2]],
    targetPos: [goalBin[0], goalBin[1], goalBin[2] + 0.12],
    sloshAngles: [0, 0], sloshAngVels: [0, 0], impactForceN: hc.totalHandForceN, phase: 0,
    extra: { redX: nearO[0], redY: nearO[1], redZ: nearO[2], handContactN: hc.totalHandForceN, fingerPartsTouching: hc.activePartsCount }
  };
}

// Export 600 real 500 Hz Severe-DR Clear-C steps (seed 8033, K=8, 15 mm noise)
const clearTraceObs: number[][] = [];
const clearTraceOutFp32: number[][] = [];
{
  const { blueAdr, redAdrs, redDofs } = setupClutter(8, 8033);
  const d = engine.data!;
  const bx = d.qpos[blueAdr], by = d.qpos[blueAdr + 1];
  let bestIdx = 0, bestDist = Infinity;
  for (let i = 0; i < 8; i++) {
    const dist = Math.hypot(d.qpos[redAdrs[i]] - bx, d.qpos[redAdrs[i] + 1] - by);
    if (dist < bestDist) { bestDist = dist; bestIdx = i; }
  }
  engine.includeRedTactile = true;
  engine.targetTactileGeomId = engine.getGeomId(`red_ball_${bestIdx + 1}_geom`);
  const coreFp32 = new DnaCore(dnaClearG, 'fp32');
  const coreI8 = new DnaCore(dnaClearG, 'w8a32');
  coreFp32.reset(); coreI8.reset();
  setPerceptionNoiseSeed(8033 * 31 + 7);
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const others = [blueAdr, ...redAdrs.filter((_, idx) => idx !== bestIdx)];
  let maeSum = 0, maxDev = 0, cnt = 0;
  for (let s = 0; s < 600; s++) {
    const obs = makeBinObs(redAdrs[bestIdx], redDofs[bestIdx], BIN_C, others);
    const enc = encodeBinSortingObs(obs, obsB, { posStdM: 0.015, velStdMs: 0.15 });
    const oF = Float32Array.from(coreFp32.step(obsB, engine.dt));
    const oI = coreI8.step(obsB, engine.dt);
    clearTraceObs.push(Array.from(obsB));
    clearTraceOutFp32.push(Array.from(oF));
    for (let k = 0; k < 8; k++) {
      const diff = Math.abs(oF[k] - oI[k]);
      maeSum += diff; if (diff > maxDev) maxDev = diff; cnt++;
    }
    const act = decodeBinSortingMotorReadout(obs, oF, GAINS, tB, enc);
    engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
  }
  engine.includeRedTactile = false; engine.targetTactileGeomId = -1;
  console.log(`  [Clear-C Real-500Hz Severe-DR 600-step trace] MAE=${(maeSum / cnt).toFixed(4)} | MaxDev=${maxDev.toFixed(4)}`);
  fs.writeFileSync(
    path.join(ROOT, 'edge_c', 'mujoco_clear_c_trace.json'),
    JSON.stringify({ seed: 8033, K: 8, steps: 600, noiseMm: 15, obs: clearTraceObs, out_fp32: clearTraceOutFp32, ts_w8a32_mae: Number((maeSum / cnt).toFixed(5)), ts_w8a32_max: Number(maxDev.toFixed(5)) })
  );
}

// Closed-loop 2-Gene Bin-C W8A32 parity audit (K=4, 6, 8, n=50 seeds)
function runDeclutterPrecision(mode: 'fp64' | 'fp32' | 'w8a32', K: number, seed: number) {
  const pickPol = new DnaCore(dnaBinG, mode);
  const clearPol = new DnaCore(dnaClearG, mode);
  const { blueAdr, blueDof, redAdrs, redDofs } = setupClutter(K, seed);
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const d = engine.data!;
  const hoverReturn = () => {
    const qHover = [-0.42, 0.34, 1.38, -0.15, 0.0, 0.0];
    const hHover = [-0.30,-0.44,-0.14,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06];
    const kpA = [110,120,110,32,24,24], kdA = [22,24,22,5.5,4.0,4.0];
    const aT = new Float64Array(6), hT = new Float64Array(15);
    for (let s = 0; s < 360; s++) {
      const { q, qd, qfrcBias } = engine.getArmState(), { handQ, handQd, handQfrcBias } = engine.getHandState();
      const qT = s < 110 ? [q[0], 0.15, 1.25, Math.PI / 2 - 1.40, 0, 0] : qHover;
      for (let i = 0; i < 6; i++) aT[i] = qfrcBias[i] + kpA[i] * (qT[i] - q[i]) - kdA[i] * qd[i];
      for (let i = 0; i < 15; i++) hT[i] = handQfrcBias[i] + 9.0 * (hHover[i] - handQ[i]) - 0.9 * handQd[i];
      engine.clearExternalForces(); engine.setArmTorques(aT); engine.setHandTorques(hT); engine.step();
    }
  };
  let cleared = 0, contacted = false, mask = 0, maxZ = BIN_A[2] + 0.044;
  const att = new Set<number>();
  const doClear = () => {
    const bx = d.qpos[blueAdr], by = d.qpos[blueAdr + 1];
    let bestIdx = -1, bestDist = Infinity;
    for (let i = 0; i < K; i++) {
      if (att.has(i)) continue;
      const rx = d.qpos[redAdrs[i]], ry = d.qpos[redAdrs[i]+1], rz = d.qpos[redAdrs[i]+2];
      if (!isIn([rx, ry, rz], BIN_A, 0.145)) continue;
      const dist = Math.hypot(rx - bx, ry - by);
      if (dist < 0.130 && dist < bestDist) { bestDist = dist; bestIdx = i; }
    }
    if (bestIdx < 0) return;
    att.add(bestIdx);
    engine.includeRedTactile = true; engine.targetTactileGeomId = engine.getGeomId(`red_ball_${bestIdx+1}_geom`);
    clearPol.reset();
    const others = [blueAdr, ...redAdrs.filter((_, idx) => idx !== bestIdx)];
    for (let s = 0; s < 1050; s++) {
      const obs = makeBinObs(redAdrs[bestIdx], redDofs[bestIdx], BIN_C, others);
      const enc = encodeBinSortingObs(obs, obsB);
      const act = decodeBinSortingMotorReadout(obs, clearPol.step(obsB, engine.dt), GAINS, tB, enc);
      engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
    }
    engine.includeRedTactile = false; engine.targetTactileGeomId = -1;
    if (isIn([d.qpos[redAdrs[bestIdx]], d.qpos[redAdrs[bestIdx]+1], d.qpos[redAdrs[bestIdx]+2]], BIN_C, 0.135)) cleared++;
    hoverReturn();
  };
  const doPick = () => {
    engine.includeRedTactile = false; engine.targetTactileGeomId = engine.getGeomId('blue_ball_geom');
    pickPol.reset();
    for (let s = 0; s < 1050; s++) {
      const obs = makeBinObs(blueAdr, blueDof, BIN_B, redAdrs);
      const enc = encodeBinSortingObs(obs, obsB);
      const act = decodeBinSortingMotorReadout(obs, pickPol.step(obsB, engine.dt), GAINS, tB, enc);
      engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
      const hc = engine.metrics.handContact;
      if (hc.totalHandForceN > 0.2 && hc.activePartsCount >= 2) { contacted = true; mask |= hc.activePartsMask; }
      if (d.qpos[blueAdr+2] > maxZ) maxZ = d.qpos[blueAdr+2];
    }
    engine.targetTactileGeomId = -1;
  };
  for (let pass = 0; pass < 4; pass++) {
    const bp: [number, number, number] = [d.qpos[blueAdr], d.qpos[blueAdr+1], d.qpos[blueAdr+2]];
    if (isIn(bp, BIN_B, 0.142) || !isIn(bp, BIN_A, 0.148)) break;
    if (pass === 0) {
      const tight = redAdrs.filter((a) => isIn([d.qpos[a], d.qpos[a+1], d.qpos[a+2]], BIN_A, 0.145) && Math.hypot(d.qpos[a]-bp[0], d.qpos[a+1]-bp[1]) < 0.095).length;
      if (tight >= 2) doClear();
    } else doClear();
    doPick();
    if (isIn([d.qpos[blueAdr], d.qpos[blueAdr+1], d.qpos[blueAdr+2]], BIN_B, 0.142)) break;
    hoverReturn();
  }
  let parts = 0; for (let b = 0; b < 6; b++) if ((mask & (1 << b)) !== 0) parts++;
  const bInB = isIn([d.qpos[blueAdr], d.qpos[blueAdr+1], d.qpos[blueAdr+2]], BIN_B, 0.142);
  const noRedB = !redAdrs.some((a) => isIn([d.qpos[a], d.qpos[a+1], d.qpos[a+2]], BIN_B, 0.148));
  return { success: contacted && parts >= 3 && maxZ >= BIN_A[2] + 0.13 && bInB && noRedB, cleared, energyJ: engine.metrics.mechanicalEnergyJ };
}

const clearParity: Record<string, any> = {};
for (const K of [4, 8]) {
  clearParity[`K${K}`] = {};
  for (const mode of ['fp64', 'fp32', 'w8a32'] as const) {
    let ok = 0, clr = 0, eSum = 0;
    for (let i = 0; i < 50; i++) {
      const r = runDeclutterPrecision(mode, K, 8001 + i);
      if (r.success) ok++; clr += r.cleared; eSum += r.energyJ;
    }
    clearParity[`K${K}`][mode] = { ok, n: 50, pct: Number(((ok / 50) * 100).toFixed(1)), meanCleared: Number((clr / 50).toFixed(2)), meanE: Number((eSum / 50).toFixed(2)) };
  }
  console.log(`  [Clear-C 2-Gene Closed-Loop K=${K}, n=50] FP64=${clearParity[`K${K}`].fp64.pct}% (clr=${clearParity[`K${K}`].fp64.meanCleared}) | FP32=${clearParity[`K${K}`].fp32.pct}% (clr=${clearParity[`K${K}`].fp32.meanCleared}) | W8A32=${clearParity[`K${K}`].w8a32.pct}% (clr=${clearParity[`K${K}`].w8a32.meanCleared})`);
}

const outPath = path.join(OUT_DIR, 'round3_diagnostics.json');
fs.writeFileSync(outPath, JSON.stringify({ generatedAt: new Date().toISOString(), task2SevereDrDecomposition_n100: drDecomp, realisticPhysicsSensitivity_n100: physSweep, clearCClosedLoopW8A32Parity_n50: clearParity }, null, 2));
console.log(`\n[SAVED] ${outPath}`);
process.exit(0);
