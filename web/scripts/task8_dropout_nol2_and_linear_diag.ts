/**
 * Task 8 Priority 4:
 *   (A) Add Dual-tau without L2 (no_l2) to the n=500 visual frame-dropout benchmark
 *       across all 5 dropout regimes (bit-for-bit identical to matched_stage2_eval.ts --mode=dropout).
 *   (B) Per-step kinematic & contact failure-mode diagnostic on Linear-152 (Task 1, n=500)
 *       comparing Nominal vs. 40% (20-40 ms) visual frame dropout to identify why 34 nominal
 *       failures flipped to catches (F->P) vs. 6 passes flipped to fail (P->F).
 *
 * Non-destructive: saves exclusively to
 *   presets/training_checkpoints/matched_stage2/task8_dropout_nol2_and_linear_diag.json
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
import type { AgentObservation, DigitalDnaGenome } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const S2_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'matched_stage2');
const CKPT_DIR = path.join(S2_DIR, 'checkpoints');
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

const FRESH_T1_500 = Array.from({ length: 500 }, (_, i) => 70001 + i);
const FRESH_T2_500 = Array.from({ length: 500 }, (_, i) => 80001 + i);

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

class Linear152Core implements Policy {
  out = new Float32Array(8);
  private W: Float64Array; private b: Float64Array;
  constructor(raw: number[]) {
    this.W = Float64Array.from(raw.slice(0, 144));
    this.b = Float64Array.from(raw.slice(144, 152));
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

interface VisualDropoutSpec { rate: number; minTicks: number; maxTicks: number; }
interface PhysPerturb { massScale?: number; frictionScale?: number; gainScale?: number; noise?: PerceptionNoiseConfig; visualDropout?: VisualDropoutSpec; }

class VisualBurstDropout {
  private rng: SeededRNG;
  private remaining = 0;
  private pOn = 0;
  private lastObjPos: [number, number, number] | null = null;
  private lastObjVel: [number, number, number] | null = null;
  private lastRed: [number, number, number] | null = null;
  public lastStepDropped = false;
  constructor(private spec: VisualDropoutSpec | undefined, seed: number) {
    this.rng = new SeededRNG(seed * 919 + Math.round((spec?.rate ?? 0) * 1000) + 17);
    if (spec && spec.rate > 0) {
      const meanDur = 0.5 * (spec.minTicks + spec.maxTicks);
      this.pOn = spec.rate / Math.max(1e-6, (1 - spec.rate) * meanDur);
    }
  }
  apply(obs: AgentObservation): AgentObservation {
    this.lastStepDropped = false;
    if (!this.spec || this.spec.rate <= 0) return obs;
    if (this.lastObjPos === null) {
      this.lastObjPos = [...obs.objectPos];
      this.lastObjVel = [...obs.objectVel];
      if (obs.extra.redX !== undefined) this.lastRed = [obs.extra.redX, obs.extra.redY ?? 0, obs.extra.redZ ?? 0];
      return obs;
    }
    let dropped = false;
    if (this.remaining > 0) { dropped = true; this.remaining--; }
    else if (this.rng.next() < this.pOn) {
      dropped = true;
      const span = this.spec.maxTicks - this.spec.minTicks + 1;
      this.remaining = this.spec.minTicks + Math.floor(this.rng.next() * span) - 1;
    }
    this.lastStepDropped = dropped;
    if (!dropped) {
      this.lastObjPos = [...obs.objectPos];
      this.lastObjVel = [...obs.objectVel];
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
  const origFric = Float64Array.from(m.geom_friction);
  const sq = Float64Array.from(d.qpos), sv = Float64Array.from(d.qvel);
  if (p.massScale && p.massScale !== 1) {
    m.body_mass[bid] *= p.massScale;
    for (let k = 0; k < 3; k++) m.body_inertia[bid * 3 + k] *= p.massScale;
    engine.mj.mj_setConst(m, d); d.qpos.set(sq); d.qvel.set(sv);
  }
  if (p.frictionScale && p.frictionScale !== 1) for (let i = 0; i < m.ngeom * 3; i++) m.geom_friction[i] *= p.frictionScale;
  engine.forward();
  return () => {
    m.body_mass[bid] = origMass;
    for (let k = 0; k < 3; k++) m.body_inertia[bid * 3 + k] = origIn[k];
    engine.mj.mj_setConst(m, d);
    m.geom_friction.set(origFric);
  };
}

function runT1Diag(engine: MujocoEngine, sc: BaseballCatchScenario, pol: Policy, seed: number, p: PhysPerturb) {
  const rng = new SeededRNG(seed * 193 + 11);
  const spin = Number(rng.range(-1.1, 1.1).toFixed(3));
  const usePrior = seed % 10 !== 1 && seed % 10 !== 6;
  const spinEst = usePrior ? spin * 0.95 : 0;
  setPerceptionNoiseSeed(seed * 31 + 7);
  sc.reset(engine, seed, { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 }, usePrior ? 2 : 1);
  const restore = applyPhys(engine, 'baseball', p);
  pol.reset();
  const dropout = new VisualBurstDropout(p.visualDropout, seed);
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;

  let firstContactStep = -1;
  let preImpactSteps = 0, preImpactDropSteps = 0, preImpactOut5Sum = 0, preImpactOut0Sum = 0, preImpactOutDeltaSq = 0;
  let prevOut: Float32Array | null = null;
  let eeXAtImpact = 0, eeYAtImpact = 0, eeZAtImpact = 0, ballXAtImpact = 0, ballYAtImpact = 0, ballZAtImpact = 0;
  let out5AtImpact = 0, dropActiveAtImpact = false;
  let totalDropSteps = 0, totalSteps = 0;

  for (let s = 0; s < maxSteps; s++) {
    const rawObs = sc.getObservation(engine);
    const obs = dropout.apply(rawObs);
    totalSteps++;
    if (dropout.lastStepDropped) totalDropSteps++;
    const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsB, p.noise);
    const out = pol.step(obsB, engine.dt);
    const contactedNow = rawObs.handContactForce > 0.2 || rawObs.activeHandPartCount > 0;
    if (firstContactStep < 0 && contactedNow) {
      firstContactStep = s;
      dropActiveAtImpact = dropout.lastStepDropped;
      out5AtImpact = out[5];
      eeXAtImpact = rawObs.eePos[0]; eeYAtImpact = rawObs.eePos[1]; eeZAtImpact = rawObs.eePos[2];
      ballXAtImpact = rawObs.objectPos[0]; ballYAtImpact = rawObs.objectPos[1]; ballZAtImpact = rawObs.objectPos[2];
    }
    // Track final ~120 ms approach window before ball reaches catch plane (x <= 0.90) and before contact
    if (firstContactStep < 0 && rawObs.objectPos[0] <= 0.95 && rawObs.objectPos[0] >= 0.48) {
      preImpactSteps++;
      if (dropout.lastStepDropped) preImpactDropSteps++;
      preImpactOut5Sum += out[5];
      preImpactOut0Sum += out[0];
      if (prevOut) {
        let d2 = 0;
        for (let k = 0; k < 8; k++) d2 += (out[k] - prevOut[k]) ** 2;
        preImpactOutDeltaSq += d2;
      }
    }
    prevOut = Float32Array.from(out);

    const act = decodeBaseballMotorReadout(obs, out, GAINS, spinEst, tB, { projY: enc.projY, projZ: enc.projZ });
    if (p.gainScale && p.gainScale !== 1) {
      for (let i = 0; i < 6; i++) act.torques[i] = obs.qfrcBias[i] + (act.torques[i] - obs.qfrcBias[i]) * p.gainScale;
      for (let i = 0; i < 15; i++) act.handTorques[i] = obs.handQfrcBias[i] + (act.handTorques[i] - obs.handQfrcBias[i]) * p.gainScale;
    }
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }
  const ev = sc.evaluateTrial(engine);
  const energyJ = engine.metrics.mechanicalEnergyJ;
  restore();
  const d = ev.discrepancy;
  let failureMode = 'success';
  if (!ev.success) {
    if ((d.fingerPartsContacted ?? 0) === 0) failureMode = 'no_contact_miss';
    else if ((d.graspHoldSeconds ?? 0) < 0.12) failureMode = 'impact_rebound_or_glancing';
    else if (!d.wristRollSurvived) failureMode = 'dropped_during_roll';
    else failureMode = 'other_fail';
  }
  return {
    seed, success: ev.success, energyJ: Number(energyJ.toFixed(2)),
    usePrior, spin,
    failureMode,
    firstContactStep,
    dropActiveAtImpact,
    dropFracTotal: Number((totalDropSteps / Math.max(1, totalSteps)).toFixed(3)),
    preImpactDropFrac: Number((preImpactDropSteps / Math.max(1, preImpactSteps)).toFixed(3)),
    preImpactMeanOut5: Number((preImpactOut5Sum / Math.max(1, preImpactSteps)).toFixed(4)),
    preImpactMeanOut0: Number((preImpactOut0Sum / Math.max(1, preImpactSteps)).toFixed(4)),
    preImpactOutJitterRms: Number(Math.sqrt(preImpactOutDeltaSq / Math.max(1, preImpactSteps)).toFixed(5)),
    out5AtImpact: Number(out5AtImpact.toFixed(4)),
    impactErrCm: firstContactStep >= 0 ? Number((Math.hypot(ballXAtImpact - eeXAtImpact, ballYAtImpact - eeYAtImpact, ballZAtImpact - eeZAtImpact) * 100).toFixed(2)) : null,
    minPocketDistCm: Number((d.minPocketDistCm ?? 99).toFixed(2)),
    closureAtArrival: Number((d.closureAtArrival ?? 0).toFixed(4)),
    postContactClosure: Number((d.postContactClosure ?? 0).toFixed(4)),
    fingerPartsContacted: d.fingerPartsContacted ?? 0,
    opposingContact: Boolean(d.opposingContact),
    graspHoldSeconds: Number((d.graspHoldSeconds ?? 0).toFixed(3)),
    wristRollSurvived: Boolean(d.wristRollSurvived),
    peakImpactForceN: Number((d.peakImpactForceN ?? 0).toFixed(2)),
  };
}

function runT2(engine: MujocoEngine, sc: BinPickAndPlaceScenario, pol: Policy, seed: number, p: PhysPerturb) {
  setPerceptionNoiseSeed(seed * 31 + 7);
  sc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' });
  sc.reset(engine, seed, { ...DEFAULT_DISTURBANCE }, 1);
  const restore = applyPhys(engine, 'blue_ball', p);
  pol.reset();
  const dropout = new VisualBurstDropout(p.visualDropout, seed);
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const rawObs = sc.getObservation(engine);
    const obs = dropout.apply(rawObs);
    const enc = encodeBinSortingObs(obs, obsB, p.noise);
    const out = pol.step(obsB, engine.dt);
    const act = decodeBinSortingMotorReadout(obs, out, GAINS, tB, enc);
    if (p.gainScale && p.gainScale !== 1) {
      for (let i = 0; i < 6; i++) act.torques[i] = obs.qfrcBias[i] + (act.torques[i] - obs.qfrcBias[i]) * p.gainScale;
      for (let i = 0; i < 15; i++) act.handTorques[i] = obs.handQfrcBias[i] + (act.handTorques[i] - obs.handQfrcBias[i]) * p.gainScale;
    }
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }
  const ev = sc.evaluateTrial(engine);
  const energyJ = engine.metrics.mechanicalEnergyJ;
  restore();
  return { success: ev.success, energyJ };
}

function selectBest(task: 'baseball' | 'bin_sorting', arch: string, seeds: number[]) {
  let best: any = null;
  for (const s of seeds) {
    const fp = path.join(CKPT_DIR, `s2_${task}_${arch}_s${s}.json`);
    if (!fs.existsSync(fp)) continue;
    const c = JSON.parse(fs.readFileSync(fp, 'utf-8'));
    if (!best || c.bestVal40 > best.bestVal40 || (c.bestVal40 === best.bestVal40 && c.bestValScore > best.bestValScore)) best = c;
  }
  return best;
}

async function main() {
  const engine = new MujocoEngine();
  await engine.init();
  const bSc = new BaseballCatchScenario();
  const binSc = new BinPickAndPlaceScenario();

  const seeds = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010];
  const nol2T1 = selectBest('baseball', 'no_l2', seeds);
  const nol2T2 = selectBest('bin_sorting', 'no_l2', seeds);
  const linT1 = selectBest('baseball', 'linear_152', [101, 202, 303, 404, 505]);

  console.log(`=== PRIORITY 4(A): Dual-tau without L2 Visual Dropout (n=500) | T1 s${nol2T1.trainSeed} (V=${nol2T1.bestVal40}/40), T2 s${nol2T2.trainSeed} (V=${nol2T2.bestVal40}/40) ===`);
  const polNoL2T1 = new DnaCore(nol2T1.genome);
  const polNoL2T2 = new DnaCore(nol2T2.genome);

  const dropConds: [string, PhysPerturb][] = [
    ['nom_0pct', {}],
    ['drop20_20to40ms', { visualDropout: { rate: 0.20, minTicks: 10, maxTicks: 20 } }],
    ['drop40_20to40ms', { visualDropout: { rate: 0.40, minTicks: 10, maxTicks: 20 } }],
    ['drop40_60to100ms', { visualDropout: { rate: 0.40, minTicks: 30, maxTicks: 50 } }],
    ['drop40_20to40ms_modDR', { massScale: 1.25, frictionScale: 0.75, gainScale: 0.90, noise: { posStdM: 0.010, velStdMs: 0.10 }, visualDropout: { rate: 0.40, minTicks: 10, maxTicks: 20 } }],
  ];

  const nol2Res: any = {
    selectedMeta: { t1Seed: nol2T1.trainSeed, t1Val40: nol2T1.bestVal40, t2Seed: nol2T2.trainSeed, t2Val40: nol2T2.bestVal40 },
    task1: {}, task2: {}
  };
  for (const [cid, p] of dropConds) {
    let ok1 = 0, e1 = 0; const pv1: number[] = [];
    for (const s of FRESH_T1_500) { const r = runT1Diag(engine, bSc, polNoL2T1, s, p); if (r.success) ok1++; pv1.push(r.success ? 1 : 0); e1 += r.energyJ; }
    let ok2 = 0, e2 = 0; const pv2: number[] = [];
    for (const s of FRESH_T2_500) { const r = runT2(engine, binSc, polNoL2T2, s, p); if (r.success) ok2++; pv2.push(r.success ? 1 : 0); e2 += r.energyJ; }
    nol2Res.task1[cid] = { ok: ok1, n: 500, pct: Number(((ok1 / 500) * 100).toFixed(1)), ci: wilsonCI(ok1, 500), meanE: Number((e1 / 500).toFixed(2)), passVec: pv1 };
    nol2Res.task2[cid] = { ok: ok2, n: 500, pct: Number(((ok2 / 500) * 100).toFixed(1)), ci: wilsonCI(ok2, 500), meanE: Number((e2 / 500).toFixed(2)), passVec: pv2 };
    console.log(`  [No-L2 Dropout ${cid}] T1=${nol2Res.task1[cid].pct}% (${nol2Res.task1[cid].meanE}J) | T2=${nol2Res.task2[cid].pct}% (${nol2Res.task2[cid].meanE}J)`);
  }

  console.log(`\n=== PRIORITY 4(B): Linear-152 (s${linT1.trainSeed}) Per-Step Trajectory Failure-Mode Audit (T1 n=500: Nom vs 40% 20-40ms Dropout) ===`);
  const polLin = new Linear152Core(linT1.rawVec);
  const nomLogs = FRESH_T1_500.map((s) => runT1Diag(engine, bSc, polLin, s, {}));
  const dropLogs = FRESH_T1_500.map((s) => runT1Diag(engine, bSc, polLin, s, { visualDropout: { rate: 0.40, minTicks: 10, maxTicks: 20 } }));

  const groups: Record<string, { nom: any; drop: any }[]> = { PP: [], FP: [], PF: [], FF: [] };
  for (let i = 0; i < 500; i++) {
    const key = `${nomLogs[i].success ? 'P' : 'F'}${dropLogs[i].success ? 'P' : 'F'}`;
    groups[key].push({ nom: nomLogs[i], drop: dropLogs[i] });
  }
  const avg = (arr: number[]) => arr.length ? Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(4)) : null;
  const modeCounts = (arr: any[]) => {
    const m: Record<string, number> = {};
    for (const x of arr) m[x.failureMode] = (m[x.failureMode] || 0) + 1;
    return m;
  };
  const summarizeGroup = (pairs: { nom: any; drop: any }[]) => ({
    count: pairs.length,
    nomFailureModes: modeCounts(pairs.map((p) => p.nom)),
    dropFailureModes: modeCounts(pairs.map((p) => p.drop)),
    nomPriorPct: avg(pairs.map((p) => p.nom.usePrior ? 100 : 0)),
    absSpinMean: avg(pairs.map((p) => Math.abs(p.nom.spin))),
    nom: {
      minPocketDistCm: avg(pairs.map((p) => p.nom.minPocketDistCm)),
      closureAtArrival: avg(pairs.map((p) => p.nom.closureAtArrival)),
      postContactClosure: avg(pairs.map((p) => p.nom.postContactClosure)),
      fingerPartsContacted: avg(pairs.map((p) => p.nom.fingerPartsContacted)),
      graspHoldSeconds: avg(pairs.map((p) => p.nom.graspHoldSeconds)),
      peakImpactForceN: avg(pairs.map((p) => p.nom.peakImpactForceN)),
      preImpactMeanOut5: avg(pairs.map((p) => p.nom.preImpactMeanOut5)),
      preImpactMeanOut0: avg(pairs.map((p) => p.nom.preImpactMeanOut0)),
      preImpactOutJitterRms: avg(pairs.map((p) => p.nom.preImpactOutJitterRms)),
      energyJ: avg(pairs.map((p) => p.nom.energyJ)),
    },
    drop: {
      minPocketDistCm: avg(pairs.map((p) => p.drop.minPocketDistCm)),
      closureAtArrival: avg(pairs.map((p) => p.drop.closureAtArrival)),
      postContactClosure: avg(pairs.map((p) => p.drop.postContactClosure)),
      fingerPartsContacted: avg(pairs.map((p) => p.drop.fingerPartsContacted)),
      graspHoldSeconds: avg(pairs.map((p) => p.drop.graspHoldSeconds)),
      peakImpactForceN: avg(pairs.map((p) => p.drop.peakImpactForceN)),
      preImpactMeanOut5: avg(pairs.map((p) => p.drop.preImpactMeanOut5)),
      preImpactMeanOut0: avg(pairs.map((p) => p.drop.preImpactMeanOut0)),
      preImpactOutJitterRms: avg(pairs.map((p) => p.drop.preImpactOutJitterRms)),
      preImpactDropFrac: avg(pairs.map((p) => p.drop.preImpactDropFrac)),
      dropActiveAtImpactPct: avg(pairs.map((p) => p.drop.dropActiveAtImpact ? 100 : 0)),
      energyJ: avg(pairs.map((p) => p.drop.energyJ)),
    }
  });

  const diagSummary = {
    seedId: linT1.trainSeed,
    nomOk: nomLogs.filter((x) => x.success).length,
    dropOk: dropLogs.filter((x) => x.success).length,
    counts: { PP: groups.PP.length, FP: groups.FP.length, PF: groups.PF.length, FF: groups.FF.length },
    groups: {
      PP: summarizeGroup(groups.PP),
      FP: summarizeGroup(groups.FP),
      PF: summarizeGroup(groups.PF),
      FF: summarizeGroup(groups.FF),
    },
    fpSeeds: groups.FP.map((p) => ({
      seed: p.nom.seed, spin: p.nom.spin, usePrior: p.nom.usePrior,
      nomFail: p.nom.failureMode, nomClosArr: p.nom.closureAtArrival, dropClosArr: p.drop.closureAtArrival,
      nomPocketCm: p.nom.minPocketDistCm, dropPocketCm: p.drop.minPocketDistCm,
      nomParts: p.nom.fingerPartsContacted, dropParts: p.drop.fingerPartsContacted,
      nomPeakF: p.nom.peakImpactForceN, dropPeakF: p.drop.peakImpactForceN,
      preDropFrac: p.drop.preImpactDropFrac, dropAtImpact: p.drop.dropActiveAtImpact,
    })),
    pfSeeds: groups.PF.map((p) => ({
      seed: p.nom.seed, spin: p.nom.spin, usePrior: p.nom.usePrior,
      dropFail: p.drop.failureMode, nomClosArr: p.nom.closureAtArrival, dropClosArr: p.drop.closureAtArrival,
      nomPocketCm: p.nom.minPocketDistCm, dropPocketCm: p.drop.minPocketDistCm,
      preDropFrac: p.drop.preImpactDropFrac, dropAtImpact: p.drop.dropActiveAtImpact,
    })),
  };

  console.log('Linear-152 Flip Counts:', diagSummary.counts);
  console.log('FP (Nominal Fail -> Dropout Pass) Summary:', JSON.stringify(diagSummary.groups.FP, null, 2));
  console.log('PF (Nominal Pass -> Dropout Fail) Summary:', JSON.stringify(diagSummary.groups.PF, null, 2));

  const outPath = path.join(S2_DIR, 'task8_dropout_nol2_and_linear_diag.json');
  fs.writeFileSync(outPath, JSON.stringify({
    gitCommit: GIT_HASH, generatedAt: new Date().toISOString(),
    priority4a_nol2_dropout: nol2Res,
    priority4b_linear152_diag: diagSummary
  }, null, 2));
  console.log(`[SAVED] ${outPath}`);
}

main().catch((e) => { console.error(e); process.exit(1); });
