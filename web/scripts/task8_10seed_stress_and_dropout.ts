/**
 * Task 8 Unified 10-Seed Stress & Visual-Dropout Evaluation (Non-Destructive)
 *
 * Strictly selects each compact architecture's representative across ALL 10 frozen Stage-2
 * seeds [101..1010] using ONLY V_val (bestVal40, bestValScore), then evaluates:
 *   --mode=stress10 --arch=linear_152|compact_mlp|full_dna|single_tau
 *       Saves to eval_stress10_{arch}.json (physics n=200, latency FIFO/ZOH n=200,
 *       T1 5-tier OOD n=100/tier, T2 clutter single-shot n=100 + retry-only n=50).
 *   --mode=dropout10
 *       Evaluates ALL 6 10-seed V_val-selected compact architectures (linear_152, compact_mlp,
 *       single_tau, full_dna, no_l2, ctrnn) on n=500 visual dropout (all 5 regimes), saving to
 *       eval_dropout10.json (never overwrites 5-seed eval_partial_obs_dropout.json!).
 */
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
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
const S2_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'matched_stage2');
const CKPT_DIR = path.join(S2_DIR, 'checkpoints');
const SEEDS_10 = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010];
const FRESH_T1_500 = Array.from({ length: 500 }, (_, i) => 70001 + i);
const FRESH_T2_500 = Array.from({ length: 500 }, (_, i) => 80001 + i);
const FRESH_T1_200 = FRESH_T1_500.slice(0, 200);
const FRESH_T2_200 = FRESH_T2_500.slice(0, 200);
const CLUTTER_100 = Array.from({ length: 100 }, (_, i) => 65001 + i);
const CLUTTER_50 = Array.from({ length: 50 }, (_, i) => 65001 + i);
const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_B: [number, number, number] = [0.56, +0.24, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const isIn = (p: [number, number, number], c: [number, number, number], h: number) =>
  Math.abs(p[0] - c[0]) <= h && Math.abs(p[1] - c[1]) <= h && p[2] >= c[2] + 0.01 && p[2] <= c[2] + 0.14;

let GIT_HASH = 'unknown';
try { GIT_HASH = execSync('git rev-parse --short HEAD', { cwd: ROOT, encoding: 'utf-8' }).trim(); } catch {}

function wilsonCI(k: number, n: number): [number, number] {
  const z = 1.959963984540054, p = k / n, d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Number((Math.max(0, c - h) * 100).toFixed(2)), Number((Math.min(1, c + h) * 100).toFixed(2))];
}

interface Policy { reset(): void; step(obs: Float32Array, dt: number): Float32Array; }

class DnaCore implements Policy {
  v = new Float64Array(16); h = new Float64Array(8); out = new Float32Array(8);
  readonly cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  private W_phys: Float64Array; private W_mem: Float64Array; private W_elig: Float64Array; private W_out: Float64Array;
  private b_soma: Float64Array; private tau_m: Float64Array; private alpha_mem: Float64Array; private beta_mem: Float64Array; private b_out: Float64Array;
  constructor(g: DigitalDnaGenome) {
    const w = g.weights;
    this.W_phys = Float64Array.from(w.W_phys); this.W_mem = Float64Array.from(w.W_mem);
    this.W_elig = Float64Array.from(w.W_elig); this.W_out = Float64Array.from(w.W_out);
    this.b_soma = Float64Array.from(w.b_soma); this.tau_m = Float64Array.from(w.tau_m);
    this.alpha_mem = Float64Array.from(w.alpha_mem); this.beta_mem = Float64Array.from(w.beta_mem);
    this.b_out = Float64Array.from(w.b_out);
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
    for (let i = 0; i < 24; i++) { let s = this.w[432 + i]; for (let j = 0; j < 18; j++) s += this.w[i * 18 + j] * obs[j]; this.h1[i] = Math.tanh(s); }
    for (let i = 0; i < 24; i++) { let s = this.w[456 + 576 + i]; for (let j = 0; j < 24; j++) s += this.w[456 + i * 24 + j] * this.h1[j]; this.h2[i] = Math.tanh(s); }
    for (let o = 0; o < 8; o++) { let s = this.w[1056 + 192 + o]; for (let j = 0; j < 24; j++) s += this.w[1056 + o * 24 + j] * this.h2[j]; this.out[o] = Math.tanh(s); }
    return this.out;
  }
}

class Linear152Core implements Policy {
  out = new Float32Array(8);
  private W: Float64Array; private b: Float64Array;
  constructor(raw: number[]) { this.W = Float64Array.from(raw.slice(0, 144)); this.b = Float64Array.from(raw.slice(144, 152)); }
  reset() {}
  step(obs: Float32Array): Float32Array {
    for (let o = 0; o < 8; o++) { let s = this.b[o]; for (let j = 0; j < 18; j++) s += this.W[o * 18 + j] * obs[j]; this.out[o] = Math.tanh(s); }
    return this.out;
  }
}

function loadCompactPolicy(ckpt: any): Policy {
  const arch = ckpt.arch as CompactArchId;
  if (arch === 'full_dna' || arch === 'single_tau' || arch === 'no_l2') return new DnaCore(ckpt.genome);
  if (arch === 'ctrnn') return new CtrnnCore(Float64Array.from(ckpt.rawVec), 0.010);
  if (arch === 'compact_mlp') return new CompactMlpCore(Float64Array.from(ckpt.rawVec));
  return new Linear152Core(ckpt.rawVec);
}

function selectValBest10(task: TaskId, arch: CompactArchId): any {
  let best: any = null;
  for (const s of SEEDS_10) {
    const c = JSON.parse(fs.readFileSync(path.join(CKPT_DIR, `s2_${task}_${arch}_s${s}.json`), 'utf-8'));
    if (!best || c.bestVal40 > best.bestVal40 || (c.bestVal40 === best.bestVal40 && c.bestValScore > best.bestValScore)) best = c;
  }
  return best;
}

interface VisualDropoutSpec { rate: number; minTicks: number; maxTicks: number; }
interface PhysPerturb {
  massScale?: number; frictionScale?: number; absFrictionMu?: number; gainScale?: number;
  noise?: PerceptionNoiseConfig; handTorqueLimitNm?: number; handDampingZeta?: number;
  vxRange?: [number, number]; spinMax?: number; delayMs?: number; directZoh?: boolean; visualDropout?: VisualDropoutSpec;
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

function runT1(engine: MujocoEngine, sc: BaseballCatchScenario, pol: Policy, seed: number, p: PhysPerturb) {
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
  const dSteps = Math.round((p.delayMs ?? 0) / 2);
  const queue: Float32Array[] = [];
  let heldArm: Float64Array | null = null, heldHand: Float64Array | null = null;
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const obs = dropout.apply(sc.getObservation(engine));
    const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsB, p.noise);
    const raw = pol.step(obsB, engine.dt);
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
    if (p.handTorqueLimitNm !== undefined) for (let i = 0; i < 15; i++) act.handTorques[i] = clamp(act.handTorques[i], -p.handTorqueLimitNm, p.handTorqueLimitNm);
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }
  const ev = sc.evaluateTrial(engine); const energyJ = engine.metrics.mechanicalEnergyJ; restore();
  return { success: ev.success, energyJ };
}

function runT2(engine: MujocoEngine, sc: BinPickAndPlaceScenario, pol: Policy, seed: number, p: PhysPerturb) {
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
    const obs = dropout.apply(sc.getObservation(engine));
    const enc = encodeBinSortingObs(obs, obsB, p.noise);
    const raw = pol.step(obsB, engine.dt);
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
    if (p.handTorqueLimitNm !== undefined) for (let i = 0; i < 15; i++) act.handTorques[i] = clamp(act.handTorques[i], -p.handTorqueLimitNm, p.handTorqueLimitNm);
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }
  const ev = sc.evaluateTrial(engine); const energyJ = engine.metrics.mechanicalEnergyJ; restore();
  return { success: ev.success, energyJ };
}

function evalBatch(fn: (s: number) => { success: boolean; energyJ: number }, seeds: number[]) {
  let ok = 0, eSum = 0; const passVec: number[] = [];
  for (const s of seeds) { const r = fn(s); if (r.success) ok++; passVec.push(r.success ? 1 : 0); eSum += r.energyJ; }
  return { ok, n: seeds.length, pct: Number(((ok / seeds.length) * 100).toFixed(1)), ci: wilsonCI(ok, seeds.length), meanE: Number((eSum / seeds.length).toFixed(2)), passVec };
}

function setupClutter(engine: MujocoEngine, K: number, seed: number, auxC: boolean) {
  const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: K, includeAuxBinC: auxC });
  engine.loadXml(xml, `s10_clut_k${K}_${auxC ? 'c' : 'n'}.xml`);
  engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0, 0]);
  engine.setHandQpos([-0.30, -0.44, -0.14, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06]);
  const blueAdr = engine.getJointQposAdr('blue_ball_free'), blueDof = engine.getJointDofAdr('blue_ball_free');
  const redAdrs = Array.from({ length: K }, (_, i) => engine.getJointQposAdr(`red_ball_${i + 1}_free`));
  const rng = new SeededRNG(seed * 733 + K * 97 + 19);
  const minSep = K <= 4 ? 0.088 : K <= 6 ? 0.080 : 0.077;
  const pts: [number, number][] = [[BIN_A[0] + rng.range(-0.072, 0.072), BIN_A[1] + rng.range(-0.072, 0.072)]];
  for (let i = 0; i < K; i++) {
    let pl: [number, number] | null = null;
    for (let a = 0; a < 250; a++) {
      const rx = BIN_A[0] + rng.range(-0.104, 0.104), ry = BIN_A[1] + rng.range(-0.104, 0.104);
      if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= minSep)) { pl = [rx, ry]; break; }
    }
    pts.push(pl ?? [BIN_A[0] + rng.range(-0.10, 0.10), BIN_A[1] + rng.range(-0.10, 0.10)]);
  }
  const d = engine.data!;
  const setB = (a: number, x: number, y: number) => { d.qpos[a] = x; d.qpos[a + 1] = y; d.qpos[a + 2] = BIN_A[2] + 0.044; d.qpos[a + 3] = 1; d.qpos[a + 4] = 0; d.qpos[a + 5] = 0; d.qpos[a + 6] = 0; };
  setB(blueAdr, pts[0][0], pts[0][1]);
  for (let i = 0; i < K; i++) setB(redAdrs[i], pts[i + 1][0], pts[i + 1][1]);
  engine.forward(); engine.resetMetrics();
  return { blueAdr, blueDof, redAdrs };
}

function makeClutterObs(engine: MujocoEngine, tAdr: number, tDof: number, others: number[], goal: [number, number, number]): AgentObservation {
  const d = engine.data!, { q, qd, qfrcBias } = engine.getArmState(), { handQ, handQd, handQfrcBias } = engine.getHandState();
  const eePos = engine.getEndEffectorPos(), eeMat = engine.getEndEffectorMat(), { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
  const hc = engine.metrics.handContact;
  let near: [number, number, number] = [0.5, -0.16, 0.284], bd = Infinity;
  for (const a of others) { const dd = Math.hypot(d.qpos[a] - eePos[0], d.qpos[a + 1] - eePos[1], d.qpos[a + 2] - eePos[2]); if (dd < bd) { bd = dd; near = [d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]]; } }
  return {
    scenario: 'bin_sorting', simTime: engine.metrics.simTime, dt: engine.dt,
    q, qd, qfrcBias, handQ, handQd, handQfrcBias, eePos, eeVel, eeMat, jacP, jacR,
    objectPos: [d.qpos[tAdr], d.qpos[tAdr + 1], d.qpos[tAdr + 2]],
    objectVel: [d.qvel[tDof], d.qvel[tDof + 1], d.qvel[tDof + 2]],
    targetPos: [goal[0], goal[1], goal[2] + 0.12],
    sloshAngles: [0, 0], sloshAngVels: [0, 0], impactForceN: hc.totalHandForceN, phase: 0,
    extra: { redX: near[0], redY: near[1], redZ: near[2], handContactN: hc.totalHandForceN, fingerPartsTouching: hc.activePartsCount }
  };
}

function runSingleShot(engine: MujocoEngine, pol: Policy, K: number, seed: number) {
  const { blueAdr, blueDof, redAdrs } = setupClutter(engine, K, seed, false);
  const d = engine.data!, obsB = new Float32Array(18), tB = new Float64Array(6);
  engine.includeRedTactile = false; engine.targetTactileGeomId = engine.getGeomId('blue_ball_geom');
  pol.reset();
  let contacted = false, mask = 0, maxBlueZ = BIN_A[2] + 0.044;
  for (let s = 0; s < 1600; s++) {
    const obs = makeClutterObs(engine, blueAdr, blueDof, redAdrs, BIN_B);
    const enc = encodeBinSortingObs(obs, obsB);
    const out = pol.step(obsB, engine.dt);
    const act = decodeBinSortingMotorReadout(obs, out, GAINS, tB, enc);
    engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
    const hc = engine.metrics.handContact;
    if (hc.activePartsCount > 0) contacted = true;
    mask |= hc.activePartsMask;
    if (d.qpos[blueAdr + 2] > maxBlueZ) maxBlueZ = d.qpos[blueAdr + 2];
  }
  engine.targetTactileGeomId = -1;
  let parts = 0; for (let b = 0; b < 6; b++) if (mask & (1 << b)) parts++;
  const blueInB = isIn([d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]], BIN_B, 0.142);
  const allRedInA = redAdrs.every((a) => isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_A, 0.145));
  const noRedInB = !redAdrs.some((a) => isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_B, 0.148));
  const clean = contacted && parts >= 3 && maxBlueZ >= BIN_A[2] + 0.13 && blueInB;
  return { success: clean && allRedInA, blueCleanNoRedInB: clean && noRedInB, energyJ: Number(engine.metrics.mechanicalEnergyJ.toFixed(2)) };
}

function runRetryOnly(engine: MujocoEngine, pol: Policy, K: number, seed: number, maxPasses = 4) {
  const { blueAdr, blueDof, redAdrs } = setupClutter(engine, K, seed, true);
  const d = engine.data!, obsB = new Float32Array(18), tB = new Float64Array(6);
  let contacted = false, mask = 0, maxBlueZ = BIN_A[2] + 0.044;
  const hoverReturn = (z = 0.72) => {
    for (let s = 0; s < 160; s++) {
      const obs = makeClutterObs(engine, blueAdr, blueDof, redAdrs, BIN_B);
      const act = decodeBinSortingMotorReadout(obs, new Float32Array([0, 0, 1.0, -1.0, 0, -0.95, -0.3, -0.3]), GAINS, tB, {
        dxB: BIN_A[0] - obs.eePos[0], dyB: BIN_A[1] - obs.eePos[1], dzB: z - obs.eePos[2],
        dxT: 0, dyT: 0, dzT: 0, horizB: 1, pocketB: 0, horizT: 0, liftProg: 0
      });
      engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
    }
  };
  for (let pass = 0; pass < maxPasses; pass++) {
    engine.includeRedTactile = false; engine.targetTactileGeomId = engine.getGeomId('blue_ball_geom');
    pol.reset();
    for (let s = 0; s < 1300; s++) {
      const obs = makeClutterObs(engine, blueAdr, blueDof, redAdrs, BIN_B);
      const enc = encodeBinSortingObs(obs, obsB);
      const out = pol.step(obsB, engine.dt);
      const act = decodeBinSortingMotorReadout(obs, out, GAINS, tB, enc);
      engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
      const hc = engine.metrics.handContact;
      if (hc.activePartsCount > 0) contacted = true;
      mask |= hc.activePartsMask;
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
  const getArg = (k: string, def = '') => { const i = args.indexOf(k); return i >= 0 && args[i + 1] ? args[i + 1] : def; };
  const mode = getArg('--mode', 'stress10');
  const engine = new MujocoEngine();
  await engine.init();
  const bSc = new BaseballCatchScenario(), binSc = new BinPickAndPlaceScenario();

  if (mode === 'stress10') {
    const arch = getArg('--arch', 'linear_152') as CompactArchId;
    const c1 = selectValBest10('baseball', arch);
    const c2 = selectValBest10('bin_sorting', arch);
    const polT1 = loadCompactPolicy(c1);
    const polT2 = loadCompactPolicy(c2);
    const out: any = {
      gitCommit: GIT_HASH, generatedAt: new Date().toISOString(), arch,
      selectedSeeds10: { baseball: c1.trainSeed, bin_sorting: c2.trainSeed, val40T1: c1.bestVal40, val40T2: c2.bestVal40 },
      physics: { task1: {}, task2: {} }, latency: { task1: {}, task2: {} }, latencyDirectZoh: { task1: {}, task2: {} },
      tiersT1: {}, clutterSingleShot: {}, clutterRetryOnly: {}
    };
    const physConds: [string, PhysPerturb][] = [
      ['default', {}], ['mu_1.5', { absFrictionMu: 1.5 }], ['mu_1.0', { absFrictionMu: 1.0 }],
      ['mu_0.8', { absFrictionMu: 0.8 }], ['mu_0.6', { absFrictionMu: 0.6 }],
      ['tau_1.5Nm', { handTorqueLimitNm: 1.5 }], ['tau_1.2Nm', { handTorqueLimitNm: 1.2 }],
      ['zeta_0.80', { handDampingZeta: 0.80 }],
      ['combined_realistic', { absFrictionMu: 0.8, handTorqueLimitNm: 1.5, handDampingZeta: 0.80 }],
    ];
    for (const [cid, p] of physConds) {
      out.physics.task1[cid] = evalBatch((s) => runT1(engine, bSc, polT1, s, p), FRESH_T1_200);
      out.physics.task2[cid] = evalBatch((s) => runT2(engine, binSc, polT2, s, p), FRESH_T2_200);
      console.log(`  [Stress10/${arch} Phys ${cid}] T1=${out.physics.task1[cid].pct}% | T2=${out.physics.task2[cid].pct}%`);
    }
    for (const ms of [0, 10, 20, 35, 100]) {
      out.latency.task1[`${ms}ms`] = evalBatch((s) => runT1(engine, bSc, polT1, s, { delayMs: ms }), FRESH_T1_200);
      out.latency.task2[`${ms}ms`] = evalBatch((s) => runT2(engine, binSc, polT2, s, { delayMs: ms }), FRESH_T2_200);
      out.latencyDirectZoh.task1[`${ms}ms`] = evalBatch((s) => runT1(engine, bSc, polT1, s, { delayMs: ms, directZoh: true }), FRESH_T1_200);
      out.latencyDirectZoh.task2[`${ms}ms`] = evalBatch((s) => runT2(engine, binSc, polT2, s, { delayMs: ms, directZoh: true }), FRESH_T2_200);
    }
    const tiers = [
      { id: 'T1_Nominal', vxRange: [1.66, 2.30] as [number, number], spinMax: 1.1, noise: undefined, seedBase: 55001 },
      { id: 'T2_FastCurve', vxRange: [2.30, 3.00] as [number, number], spinMax: 1.8, noise: { posStdM: 0.008, velStdMs: 0.08 }, seedBase: 55101 },
      { id: 'T3_HighSpeed', vxRange: [3.00, 3.60] as [number, number], spinMax: 2.4, noise: { posStdM: 0.012, velStdMs: 0.12 }, seedBase: 55201 },
      { id: 'T4_Extreme', vxRange: [3.60, 4.20] as [number, number], spinMax: 3.0, noise: { posStdM: 0.018, velStdMs: 0.18 }, seedBase: 55301 },
      { id: 'T5_Limit', vxRange: [4.20, 4.80] as [number, number], spinMax: 3.5, noise: { posStdM: 0.025, velStdMs: 0.25 }, seedBase: 55401 },
    ];
    for (const t of tiers) {
      const seeds = Array.from({ length: 100 }, (_, i) => t.seedBase + i);
      out.tiersT1[t.id] = evalBatch((s) => runT1(engine, bSc, polT1, s, { vxRange: t.vxRange, spinMax: t.spinMax, noise: t.noise }), seeds);
    }
    for (const K of [2, 4, 6, 8, 10]) {
      let ok = 0, noRedB = 0, eS = 0; const pv: number[] = [];
      for (const s of CLUTTER_100) { const r = runSingleShot(engine, polT2, K, s); if (r.success) ok++; if (r.blueCleanNoRedInB) noRedB++; pv.push(r.success ? 1 : 0); eS += r.energyJ; }
      out.clutterSingleShot[`K${K}`] = { ok, n: 100, pct: ok, ci: wilsonCI(ok, 100), blueCleanNoRedInB_pct: noRedB, meanE: Number((eS / 100).toFixed(2)), passVec: pv };
      let rOk = 0, rSt = 0, rE = 0; const rp: number[] = [], rs: number[] = [];
      for (const s of CLUTTER_50) { const r = runRetryOnly(engine, polT2, K, s, 4); if (r.success) rOk++; if (r.strictContained) rSt++; rp.push(r.success ? 1 : 0); rs.push(r.strictContained ? 1 : 0); rE += r.energyJ; }
      out.clutterRetryOnly[`K${K}`] = { ok: rOk, n: 50, pct: Number(((rOk / 50) * 100).toFixed(1)), ci: wilsonCI(rOk, 50), strictOk: rSt, strictPct: Number(((rSt / 50) * 100).toFixed(1)), strictCi: wilsonCI(rSt, 50), meanE: Number((rE / 50).toFixed(2)), passVec: rp, strictVec: rs };
    }
    const outPath = path.join(S2_DIR, `eval_stress10_${arch}.json`);
    fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
    console.log(`[SAVED] ${outPath}`);
    process.exit(0);
  }

  if (mode === 'dropout10') {
    const archArg = getArg('--arch', 'all');
    const archs: CompactArchId[] = archArg === 'all' ? ['linear_152', 'compact_mlp', 'single_tau', 'full_dna', 'no_l2', 'ctrnn'] : [archArg as CompactArchId];
    const dropConds: [string, PhysPerturb][] = [
      ['nom_0pct', {}],
      ['drop20_20to40ms', { visualDropout: { rate: 0.20, minTicks: 10, maxTicks: 20 } }],
      ['drop40_20to40ms', { visualDropout: { rate: 0.40, minTicks: 10, maxTicks: 20 } }],
      ['drop40_60to100ms', { visualDropout: { rate: 0.40, minTicks: 30, maxTicks: 50 } }],
      ['drop40_20to40ms_modDR', { massScale: 1.25, frictionScale: 0.75, gainScale: 0.90, noise: { posStdM: 0.010, velStdMs: 0.10 }, visualDropout: { rate: 0.40, minTicks: 10, maxTicks: 20 } }],
    ];
    for (const a of archs) {
      const c1 = selectValBest10('baseball', a);
      const c2 = selectValBest10('bin_sorting', a);
      const p1 = loadCompactPolicy(c1), p2 = loadCompactPolicy(c2);
      const out: any = {
        gitCommit: GIT_HASH, generatedAt: new Date().toISOString(), arch: a, n: 500,
        selectedSeeds10: { t1Seed: c1.trainSeed, t1Val40: c1.bestVal40, t2Seed: c2.trainSeed, t2Val40: c2.bestVal40 },
        task1: {}, task2: {}
      };
      for (const [cid, p] of dropConds) {
        out.task1[cid] = evalBatch((s) => runT1(engine, bSc, p1, s, p), FRESH_T1_500);
        out.task2[cid] = evalBatch((s) => runT2(engine, binSc, p2, s, p), FRESH_T2_500);
        console.log(`  [Drop10 ${a} ${cid}] T1=${out.task1[cid].pct}% | T2=${out.task2[cid].pct}%`);
      }
      const outPath = path.join(S2_DIR, `eval_dropout10_${a}.json`);
      fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
      console.log(`[SAVED] ${outPath}`);
    }
    process.exit(0);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
