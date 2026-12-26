/**
 * Task 8 Priority 3(C): Evaluate Single-tau-Taught Heavy Imitation Baselines
 *
 * Evaluates MLP-256, LSTM-128, ACT (0 ms & 4 ms CPU), and Diffusion (0 ms & 14 ms CPU)
 * trained from Single-tau demonstrations across:
 *   1. Fresh n=500 untouched test suites (70001..70500 / 80001..80500): Nominal & Severe DR
 *   2. Fresh n=500 visual frame-dropout benchmark (MLP-256 & LSTM-128, all 5 regimes)
 *   3. Fresh n=200 realistic physics sensitivity (MLP-256 & LSTM-128, all 9 conditions)
 *   4. Task 1 5-tier OOD dynamic stress (55001..55500, n=100/tier, MLP-256 & LSTM-128)
 *
 * Saves exclusively to presets/training_checkpoints/matched_stage2/task8_single_tau_heavy_eval.json
 */
import fs from 'node:fs';
import path from 'node:path';
import { execSync, spawn } from 'node:child_process';
import readline from 'node:readline';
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
import type { AgentObservation } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const S2_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'matched_stage2');
const MODEL_DIR = path.join(S2_DIR, 'single_tau_heavy_models');
const PY_EXE = process.env.PYTHON_BIN || 'python';
const SERVER_PY = path.join(ROOT, 'web', 'scripts', 'bench_heavy_server.py');

let GIT_HASH = 'unknown';
try { GIT_HASH = execSync('git rev-parse --short HEAD', { cwd: ROOT, encoding: 'utf-8' }).trim(); } catch {}

const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const FRESH_T1_500 = Array.from({ length: 500 }, (_, i) => 70001 + i);
const FRESH_T2_500 = Array.from({ length: 500 }, (_, i) => 80001 + i);
const FRESH_T1_200 = FRESH_T1_500.slice(0, 200);
const FRESH_T2_200 = FRESH_T2_500.slice(0, 200);

function wilsonCI(k: number, n: number): [number, number] {
  const z = 1.959963984540054, p = k / n, d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Number((Math.max(0, c - h) * 100).toFixed(2)), Number((Math.min(1, c + h) * 100).toFixed(2))];
}

interface Policy { reset(): void; step(obs: Float32Array, dt: number): Promise<Float32Array> | Float32Array; }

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

class HeavyBridge {
  private proc: ReturnType<typeof spawn>; private rl: readline.Interface;
  private queue: ((v: number[][]) => void)[] = []; private readyRes!: () => void; public ready: Promise<void>;
  constructor() {
    this.ready = new Promise((r) => { this.readyRes = r; });
    this.proc = spawn(PY_EXE, [SERVER_PY, '--cuda'], {
      env: { ...process.env, HEAVY_MODEL_DIR: MODEL_DIR },
      stdio: ['pipe', 'pipe', 'inherit']
    });
    this.rl = readline.createInterface({ input: this.proc.stdout! });
    this.rl.on('line', (line) => {
      const msg = JSON.parse(line);
      if (msg.ready) { this.readyRes(); return; }
      this.queue.shift()?.(msg.chunk);
    });
  }
  predict(task: 'baseball' | 'bin_sorting', model: 'act_tf' | 'diffusion1d', hist: number[][]): Promise<number[][]> {
    return new Promise((res) => { this.queue.push(res); this.proc.stdin!.write(JSON.stringify({ cmd: 'predict', task, model, hist }) + '\n'); });
  }
  close() { try { this.proc.stdin!.write(JSON.stringify({ cmd: 'quit' }) + '\n'); } catch {} this.rl.close(); this.proc.kill(); }
}

class ChunkedGenPolicy implements Policy {
  private hist: number[][] = []; private chunk: number[][] = []; private idx = 0;
  private pending: { deliverAt: number; chunk: number[][] } | null = null;
  private stepCount = 0; private nextQuery = 0; private out = new Float32Array(8);
  constructor(private br: HeavyBridge, private task: 'baseball' | 'bin_sorting', private model: 'act_tf' | 'diffusion1d', private histLen: number, private execHorizon: number, private delaySteps = 0) {}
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

interface VisualDropoutSpec { rate: number; minTicks: number; maxTicks: number; }
interface PhysPerturb {
  massScale?: number; frictionScale?: number; absFrictionMu?: number; gainScale?: number;
  noise?: PerceptionNoiseConfig; handTorqueLimitNm?: number; handDampingZeta?: number;
  vxRange?: [number, number]; spinMax?: number; visualDropout?: VisualDropoutSpec;
}

class VisualBurstDropout {
  private rng: SeededRNG; private remaining = 0; private pOn = 0;
  private lastObjPos: [number, number, number] | null = null; private lastObjVel: [number, number, number] | null = null; private lastRed: [number, number, number] | null = null;
  constructor(private spec: VisualDropoutSpec | undefined, seed: number) {
    this.rng = new SeededRNG(seed * 919 + Math.round((spec?.rate ?? 0) * 1000) + 17);
    if (spec && spec.rate > 0) this.pOn = spec.rate / Math.max(1e-6, (1 - spec.rate) * 0.5 * (spec.minTicks + spec.maxTicks));
  }
  apply(obs: AgentObservation): AgentObservation {
    if (!this.spec || this.spec.rate <= 0) return obs;
    if (this.lastObjPos === null) {
      this.lastObjPos = [...obs.objectPos]; this.lastObjVel = [...obs.objectVel];
      if (obs.extra.redX !== undefined) this.lastRed = [obs.extra.redX, obs.extra.redY ?? 0, obs.extra.redZ ?? 0];
      return obs;
    }
    let dropped = false;
    if (this.remaining > 0) { dropped = true; this.remaining--; }
    else if (this.rng.next() < this.pOn) { dropped = true; this.remaining = this.spec.minTicks + Math.floor(this.rng.next() * (this.spec.maxTicks - this.spec.minTicks + 1)) - 1; }
    if (!dropped) {
      this.lastObjPos = [...obs.objectPos]; this.lastObjVel = [...obs.objectVel];
      if (obs.extra.redX !== undefined) this.lastRed = [obs.extra.redX, obs.extra.redY ?? 0, obs.extra.redZ ?? 0];
      return obs;
    }
    const extraCopy = { ...obs.extra };
    if (this.lastRed) { extraCopy.redX = this.lastRed[0]; extraCopy.redY = this.lastRed[1]; extraCopy.redZ = this.lastRed[2]; }
    return { ...obs, objectPos: [...this.lastObjPos], objectVel: [...this.lastObjVel], extra: extraCopy };
  }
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
    engine.mj.mj_setConst(m, d); m.geom_friction.set(origFric); m.geom_solref.set(origSol);
  };
}

async function runT1(engine: MujocoEngine, sc: BaseballCatchScenario, pol: Policy, seed: number, p: PhysPerturb) {
  const rng = new SeededRNG(seed * 193 + 11);
  const spin = Number(rng.range(-(p.spinMax ?? 1.1), p.spinMax ?? 1.1).toFixed(3));
  const usePrior = seed % 10 !== 1 && seed % 10 !== 6;
  const spinEst = usePrior ? spin * 0.95 : 0;
  setPerceptionNoiseSeed(seed * 31 + 7);
  sc.reset(engine, seed, { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 }, usePrior ? 2 : 1);
  if (p.vxRange) {
    const adr = engine.getJointQposAdr('baseball_free'), dof = engine.getJointDofAdr('baseball_free');
    const d = engine.data!;
    const speed = rng.range(p.vxRange[0], p.vxRange[1]);
    const tFlight = (d.qpos[adr] - 0.58) / speed;
    d.qvel[dof] = -speed;
    d.qvel[dof + 1] = (rng.range(-0.29, 0.29) - d.qpos[adr + 1] - 0.5 * spin * tFlight * tFlight) / tFlight;
    d.qvel[dof + 2] = (rng.range(0.57, 0.87) - d.qpos[adr + 2] + 0.5 * 9.81 * tFlight * tFlight) / tFlight;
    engine.forward();
  }
  const restore = applyPhys(engine, 'baseball', p);
  pol.reset();
  const dropout = new VisualBurstDropout(p.visualDropout, seed);
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const obs = dropout.apply(sc.getObservation(engine));
    const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsB, p.noise);
    const out = await pol.step(obsB, engine.dt);
    const act = decodeBaseballMotorReadout(obs, out, GAINS, spinEst, tB, { projY: enc.projY, projZ: enc.projZ });
    if (p.gainScale && p.gainScale !== 1) {
      for (let i = 0; i < 6; i++) act.torques[i] = obs.qfrcBias[i] + (act.torques[i] - obs.qfrcBias[i]) * p.gainScale;
      for (let i = 0; i < 15; i++) act.handTorques[i] = obs.handQfrcBias[i] + (act.handTorques[i] - obs.handQfrcBias[i]) * p.gainScale;
    }
    if (p.handTorqueLimitNm !== undefined) for (let i = 0; i < 15; i++) act.handTorques[i] = clamp(act.handTorques[i], -p.handTorqueLimitNm, p.handTorqueLimitNm);
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }
  const ev = sc.evaluateTrial(engine); const energyJ = engine.metrics.mechanicalEnergyJ; restore();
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
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const obs = dropout.apply(sc.getObservation(engine));
    const enc = encodeBinSortingObs(obs, obsB, p.noise);
    const out = await pol.step(obsB, engine.dt);
    const act = decodeBinSortingMotorReadout(obs, out, GAINS, tB, enc);
    if (p.gainScale && p.gainScale !== 1) {
      for (let i = 0; i < 6; i++) act.torques[i] = obs.qfrcBias[i] + (act.torques[i] - obs.qfrcBias[i]) * p.gainScale;
      for (let i = 0; i < 15; i++) act.handTorques[i] = obs.handQfrcBias[i] + (act.handTorques[i] - obs.handQfrcBias[i]) * p.gainScale;
    }
    if (p.handTorqueLimitNm !== undefined) for (let i = 0; i < 15; i++) act.handTorques[i] = clamp(act.handTorques[i], -p.handTorqueLimitNm, p.handTorqueLimitNm);
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }
  const ev = sc.evaluateTrial(engine); const energyJ = engine.metrics.mechanicalEnergyJ; restore();
  return { success: ev.success, energyJ };
}

async function evalBatch(fn: (s: number) => Promise<{ success: boolean; energyJ: number }>, seeds: number[]) {
  let ok = 0, eSum = 0; const passVec: number[] = [];
  for (const s of seeds) { const r = await fn(s); if (r.success) ok++; passVec.push(r.success ? 1 : 0); eSum += r.energyJ; }
  return { ok, n: seeds.length, pct: Number(((ok / seeds.length) * 100).toFixed(1)), ci: wilsonCI(ok, seeds.length), meanE: Number((eSum / seeds.length).toFixed(2)), passVec };
}

async function main() {
  const engine = new MujocoEngine();
  await engine.init();
  const bSc = new BaseballCatchScenario(), binSc = new BinPickAndPlaceScenario();
  const SEV: PhysPerturb = { massScale: 1.4, frictionScale: 0.65, gainScale: 0.85, noise: { posStdM: 0.015, velStdMs: 0.15 } };
  const br = new HeavyBridge();
  await br.ready;

  const out: any = {
    gitCommit: GIT_HASH, generatedAt: new Date().toISOString(),
    teacher: 'single_tau_val_selected',
    demoMeta: JSON.parse(fs.readFileSync(path.join(S2_DIR, 'task8_single_tau_demo_meta.json'), 'utf-8')),
    heavy500: { baseball: {}, bin_sorting: {} },
    dropout500: { task1: {}, task2: {} },
    physics200: { task1: {}, task2: {} },
    tiersT1: {}
  };

  // 1. Fresh n=500 Nom & Severe DR across all 4 Single-tau-taught heavy architectures
  for (const task of ['baseball', 'bin_sorting'] as const) {
    const seeds = task === 'baseball' ? FRESH_T1_500 : FRESH_T2_500;
    const runFn = (pol: Policy, p: PhysPerturb) => (s: number) => task === 'baseball' ? runT1(engine, bSc, pol, s, p) : runT2(engine, binSc, pol, s, p);
    const pols: Record<string, Policy> = {
      Heavy_MLP256: new HeavyMlp256(path.join(MODEL_DIR, `${task}_mlp256.json`)),
      Heavy_LSTM128: new HeavyLstm128(path.join(MODEL_DIR, `${task}_lstm128.json`)),
      ACT_0ms: new ChunkedGenPolicy(br, task, 'act_tf', 8, 8, 0),
      ACT_4ms_CPU: new ChunkedGenPolicy(br, task, 'act_tf', 8, 8, 2),
      Diffusion_0ms: new ChunkedGenPolicy(br, task, 'diffusion1d', 4, 16, 0),
      Diffusion_14ms_CPU: new ChunkedGenPolicy(br, task, 'diffusion1d', 4, 16, 7),
    };
    for (const [nm, pol] of Object.entries(pols)) {
      const t0 = performance.now();
      const nom = await evalBatch(runFn(pol, {}), seeds);
      const dr = await evalBatch(runFn(pol, SEV), seeds);
      out.heavy500[task][nm] = { nom, dr };
      console.log(`[ST-HEAVY500 ${task}/${nm}] Nom=${nom.pct}% (${nom.meanE}J) DR=${dr.pct}% (${dr.meanE}J) | ${((performance.now() - t0) / 1000).toFixed(1)}s`);
    }
  }
  br.close();

  // 2. Dropout n=500 + Physics n=200 + OOD Tiers n=100 for Single-tau-taught MLP-256 & LSTM-128
  const polPair: Record<string, [Policy, Policy]> = {
    heavy_mlp256: [new HeavyMlp256(path.join(MODEL_DIR, 'baseball_mlp256.json')), new HeavyMlp256(path.join(MODEL_DIR, 'bin_sorting_mlp256.json'))],
    heavy_lstm128: [new HeavyLstm128(path.join(MODEL_DIR, 'baseball_lstm128.json')), new HeavyLstm128(path.join(MODEL_DIR, 'bin_sorting_lstm128.json'))],
  };

  const dropConds: [string, PhysPerturb][] = [
    ['nom_0pct', {}],
    ['drop20_20to40ms', { visualDropout: { rate: 0.20, minTicks: 10, maxTicks: 20 } }],
    ['drop40_20to40ms', { visualDropout: { rate: 0.40, minTicks: 10, maxTicks: 20 } }],
    ['drop40_60to100ms', { visualDropout: { rate: 0.40, minTicks: 30, maxTicks: 50 } }],
    ['drop40_20to40ms_modDR', { massScale: 1.25, frictionScale: 0.75, gainScale: 0.90, noise: { posStdM: 0.010, velStdMs: 0.10 }, visualDropout: { rate: 0.40, minTicks: 10, maxTicks: 20 } }],
  ];
  for (const [cid, p] of dropConds) {
    out.dropout500.task1[cid] = {};
    out.dropout500.task2[cid] = {};
    for (const [nm, [p1, p2]] of Object.entries(polPair)) {
      out.dropout500.task1[cid][nm] = await evalBatch((s) => runT1(engine, bSc, p1, s, p), FRESH_T1_500);
      out.dropout500.task2[cid][nm] = await evalBatch((s) => runT2(engine, binSc, p2, s, p), FRESH_T2_500);
      console.log(`  [ST-Dropout ${cid} ${nm}] T1=${out.dropout500.task1[cid][nm].pct}% | T2=${out.dropout500.task2[cid][nm].pct}%`);
    }
  }

  const physConds: [string, PhysPerturb][] = [
    ['default', {}], ['mu_1.5', { absFrictionMu: 1.5 }], ['mu_1.0', { absFrictionMu: 1.0 }],
    ['mu_0.8', { absFrictionMu: 0.8 }], ['mu_0.6', { absFrictionMu: 0.6 }],
    ['tau_1.5Nm', { handTorqueLimitNm: 1.5 }], ['tau_1.2Nm', { handTorqueLimitNm: 1.2 }],
    ['zeta_0.80', { handDampingZeta: 0.80 }],
    ['combined_realistic', { absFrictionMu: 0.8, handTorqueLimitNm: 1.5, handDampingZeta: 0.80 }],
  ];
  for (const [cid, p] of physConds) {
    out.physics200.task1[cid] = {};
    out.physics200.task2[cid] = {};
    for (const [nm, [p1, p2]] of Object.entries(polPair)) {
      out.physics200.task1[cid][nm] = await evalBatch((s) => runT1(engine, bSc, p1, s, p), FRESH_T1_200);
      out.physics200.task2[cid][nm] = await evalBatch((s) => runT2(engine, binSc, p2, s, p), FRESH_T2_200);
      console.log(`  [ST-Phys ${cid} ${nm}] T1=${out.physics200.task1[cid][nm].pct}% | T2=${out.physics200.task2[cid][nm].pct}%`);
    }
  }

  const tiers = [
    { id: 'T1_Nominal', vxRange: [1.66, 2.30] as [number, number], spinMax: 1.1, noise: undefined, seedBase: 55001 },
    { id: 'T2_FastCurve', vxRange: [2.30, 3.00] as [number, number], spinMax: 1.8, noise: { posStdM: 0.008, velStdMs: 0.08 }, seedBase: 55101 },
    { id: 'T3_HighSpeed', vxRange: [3.00, 3.60] as [number, number], spinMax: 2.4, noise: { posStdM: 0.012, velStdMs: 0.12 }, seedBase: 55201 },
    { id: 'T4_Extreme', vxRange: [3.60, 4.20] as [number, number], spinMax: 3.0, noise: { posStdM: 0.018, velStdMs: 0.18 }, seedBase: 55301 },
    { id: 'T5_Limit', vxRange: [4.20, 4.80] as [number, number], spinMax: 3.5, noise: { posStdM: 0.025, velStdMs: 0.25 }, seedBase: 55401 },
  ];
  for (const [nm, [p1]] of Object.entries(polPair)) {
    out.tiersT1[nm] = {};
    for (const t of tiers) {
      const seeds = Array.from({ length: 100 }, (_, i) => t.seedBase + i);
      out.tiersT1[nm][t.id] = await evalBatch((s) => runT1(engine, bSc, p1, s, { vxRange: t.vxRange, spinMax: t.spinMax, noise: t.noise }), seeds);
      console.log(`  [ST-Tiers ${nm} ${t.id}] ${out.tiersT1[nm][t.id].pct}%`);
    }
  }

  const outPath = path.join(S2_DIR, 'task8_single_tau_heavy_eval.json');
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
  console.log(`[SAVED] ${outPath}`);
  process.exit(0);
}

main().catch((e) => { console.error(e); process.exit(1); });
