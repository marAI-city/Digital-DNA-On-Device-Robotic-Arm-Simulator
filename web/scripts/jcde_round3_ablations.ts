/**
 * JCDE Round 3 Comprehensive Ablation & Co-Design Verification Suite (n = 100 unseen seeds):
 *   1. Post-hoc structural ablations on n=100 unseen seeds (Nominal + Severe DR + Wilson CIs + McNemar p):
 *      - Full Dual-Timescale DNA (N=16, M=8, 728 active params)
 *      - Post-hoc Single-Timescale (tau_m = 2 ms for all i)
 *      - Post-hoc Memory-Less (W_mem = 0, M=0)
 *      - Post-hoc Zero Eligibility Projection (W_elig = 0)
 *   2. From-Scratch Single-Timescale DNA (tau_m = 2 ms for all i, 3 seeds, exact SPG-NES + DR + L2)
 *   3. Matched-Parameter Standard CTRNN (N=16, uniform tau_m = 10 ms, full 16x16 W_rec, NO h_t, 712 active params, 3 seeds)
 *   4. L2 Regularization (lambda = 0 vs. lambda > 0) Quantization Co-Design Ablation:
 *      max|W|, max|W_hat - W|, 500 Hz readout MAE/MaxDev, and FP32 vs. W8A32 n=100 accuracy.
 */
import fs from 'node:fs';
import path from 'node:path';
import { MujocoEngine } from '../src/physics/mujocoEngine';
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
import type { DigitalDnaGenome, DisturbanceParams } from '../src/types';

type TaskId = 'baseball' | 'bin_sorting';
const ROOT = path.resolve(process.cwd(), '..');
const OUT_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'round3_final');
fs.mkdirSync(OUT_DIR, { recursive: true });

const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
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
    return Math.sqrt(-2 * Math.log(Math.max(1e-12, this.next()))) * Math.cos(2 * Math.PI * this.next());
  }
}

function wilsonCI(k: number, n: number): [number, number] {
  const z = 1.959963984540054, p = k / n, d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Number((Math.max(0, c - h) * 100).toFixed(1)), Number((Math.min(1, c + h) * 100).toFixed(1))];
}
function logFact(n: number): number { let s = 0; for (let i = 2; i <= n; i++) s += Math.log(i); return s; }
function logChoose(n: number, k: number): number { return k < 0 || k > n ? -Infinity : logFact(n) - logFact(k) - logFact(n - k); }
function exactMcNemarP(a: boolean[], b: boolean[]): number {
  let b10 = 0, b01 = 0;
  for (let i = 0; i < a.length; i++) { if (a[i] && !b[i]) b10++; else if (!a[i] && b[i]) b01++; }
  const n = b10 + b01;
  if (n === 0) return 1.0;
  const kMin = Math.min(b10, b01);
  let tail = 0;
  for (let k = 0; k <= kMin; k++) tail += Math.exp(logChoose(n, k) - n * Math.log(2));
  return Number(Math.min(1, 2 * tail).toExponential(2));
}

function quantizeStats(tensors: number[][]) {
  let maxW = 0, maxErr = 0;
  const deqTensors: Float64Array[] = [];
  for (const arr of tensors) {
    let ma = 1e-8;
    for (const v of arr) if (Math.abs(v) > ma) ma = Math.abs(v);
    if (ma > maxW) maxW = ma;
    const scale = ma / 127.0;
    const out = new Float64Array(arr.length);
    for (let i = 0; i < arr.length; i++) {
      const q = clamp(Math.round(arr[i] / scale), -127, 127);
      const vq = Math.fround(q * Math.fround(scale));
      out[i] = vq;
      const err = Math.abs(vq - arr[i]);
      if (err > maxErr) maxErr = err;
    }
    deqTensors.push(out);
  }
  return { maxW: Number(maxW.toFixed(4)), maxErr: Number(maxErr.toFixed(5)), deqTensors };
}

interface Core { reset(): void; step(obs: Float32Array, dt: number): Float32Array; }

class DnaCore implements Core {
  v = new Float64Array(16); h = new Float64Array(8); out = new Float32Array(8);
  readonly cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  private W_phys: Float64Array; private W_mem: Float64Array;
  private W_elig: Float64Array; private W_out: Float64Array;
  private b_soma: Float64Array; private tau_m: Float64Array;
  private alpha_mem: Float64Array; private beta_mem: Float64Array; private b_out: Float64Array;

  constructor(g: DigitalDnaGenome, mode: 'fp64' | 'fp32' | 'w8a32' = 'fp64') {
    const w = g.weights;
    if (mode === 'w8a32') {
      const qs = quantizeStats([w.W_phys, w.W_mem, w.W_elig, w.W_out]);
      [this.W_phys, this.W_mem, this.W_elig, this.W_out] = qs.deqTensors;
    } else if (mode === 'fp32') {
      this.W_phys = Float64Array.from(Float32Array.from(w.W_phys));
      this.W_mem = Float64Array.from(Float32Array.from(w.W_mem));
      this.W_elig = Float64Array.from(Float32Array.from(w.W_elig));
      this.W_out = Float64Array.from(Float32Array.from(w.W_out));
    } else {
      this.W_phys = Float64Array.from(w.W_phys);
      this.W_mem = Float64Array.from(w.W_mem);
      this.W_elig = Float64Array.from(w.W_elig);
      this.W_out = Float64Array.from(w.W_out);
    }
    const cv = (a: number[]) => mode === 'fp64' ? Float64Array.from(a) : Float64Array.from(Float32Array.from(a));
    this.b_soma = cv(w.b_soma); this.tau_m = cv(w.tau_m);
    this.alpha_mem = cv(w.alpha_mem); this.beta_mem = cv(w.beta_mem); this.b_out = cv(w.b_out);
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

/**
 * Standard Single-Timescale CTRNN (Beer 1995):
 *   N = 16 somatic neurons, uniform tau_m = 10 ms, full 16x16 recurrent W_rec, NO separate slow eligibility latch h_t.
 *   Active parameters = W_in(288) + W_rec(256) + b(16) + tau_m(16) + W_out(128) + b_out(8) = 712 (trainable synaptic D = 696).
 */
class StandardCtrnnCore implements Core {
  v = new Float64Array(16); vNext = new Float64Array(16); out = new Float32Array(8);
  constructor(private vec: Float64Array, private tauM = 0.010) {}
  reset() { this.v.fill(0); }
  step(obs: Float32Array, dt: number): Float32Array {
    // vec layout (D = 696): W_in(288), W_rec(256), b(16), W_out(128), b_out(8)
    const wInOff = 0, wRecOff = 288, bOff = 544, wOutOff = 560, bOutOff = 688;
    const rate = dt / Math.max(dt, this.tauM);
    for (let i = 0; i < 16; i++) {
      let pre = this.vec[bOff + i];
      const rIn = wInOff + i * 18, rRec = wRecOff + i * 16;
      for (let j = 0; j < 18; j++) pre += this.vec[rIn + j] * obs[j];
      for (let j = 0; j < 16; j++) pre += this.vec[rRec + j] * this.v[j];
      this.vNext[i] = this.v[i] + rate * (-this.v[i] + Math.tanh(pre));
    }
    this.v.set(this.vNext);
    for (let o = 0; o < 8; o++) {
      let s = this.vec[bOutOff + o];
      const rOut = wOutOff + o * 16;
      for (let i = 0; i < 16; i++) s += this.vec[rOut + i] * this.v[i];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

function genomeFromVec(template: DigitalDnaGenome, vec: Float64Array): DigitalDnaGenome {
  const g: DigitalDnaGenome = JSON.parse(JSON.stringify(template));
  let off = 0;
  g.weights.W_phys = Array.from(vec.subarray(off, off + 288)); off += 288;
  g.weights.W_mem = Array.from(vec.subarray(off, off + 128)); off += 128;
  g.weights.b_soma = Array.from(vec.subarray(off, off + 16)); off += 16;
  g.weights.W_elig = Array.from(vec.subarray(off, off + 128)); off += 128;
  g.weights.W_out = Array.from(vec.subarray(off, off + 128)); off += 128;
  g.weights.b_out = Array.from(vec.subarray(off, off + 8));
  return g;
}

interface RolloutRes { success: boolean; energyJ: number; handEnergyJ: number; fitness: number; }

function runEpisode(
  engine: MujocoEngine,
  task: TaskId,
  baseballSc: BaseballCatchScenario,
  binSc: BinPickAndPlaceScenario,
  core: Core,
  seed: number,
  opts: { severeDR?: boolean; lightDR?: boolean } = {}
): RolloutRes {
  const isSev = Boolean(opts.severeDR);
  const isLight = Boolean(opts.lightDR);
  const massScale = isSev ? 1.40 : isLight ? 1.15 : 1.0;
  const fricScale = isSev ? 0.65 : isLight ? 0.85 : 1.0;
  const gainScale = isSev ? 0.85 : isLight ? 0.95 : 1.0;
  const noise: PerceptionNoiseConfig | undefined = isSev
    ? { posStdM: 0.015, velStdMs: 0.15 }
    : isLight
      ? { posStdM: 0.006, velStdMs: 0.06 }
      : undefined;

  let spinEst = 0;
  setPerceptionNoiseSeed(seed * 31 + 7);
  if (task === 'baseball') {
    const rng = new SeededRNG(seed * 193 + 11);
    const spin = Number(rng.range(-1.1, 1.1).toFixed(3));
    const usePrior = seed % 10 !== 1 && seed % 10 !== 6;
    spinEst = usePrior ? spin * 0.95 : 0;
    const dist: DisturbanceParams = { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 };
    baseballSc.reset(engine, seed, dist, usePrior ? 2 : 1);
  } else {
    binSc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' });
    binSc.reset(engine, seed, { ...DEFAULT_DISTURBANCE }, 1);
  }

  const m = engine.model!;
  const d = engine.data!;
  const bid = engine.getBodyId(task === 'baseball' ? 'baseball' : 'blue_ball');
  const origMass = m.body_mass[bid];
  const origIn = [m.body_inertia[bid*3], m.body_inertia[bid*3+1], m.body_inertia[bid*3+2]];
  const origFric = Float64Array.from(m.geom_friction);
  if (massScale !== 1.0 || fricScale !== 1.0) {
    const sq = Float64Array.from(d.qpos), sv = Float64Array.from(d.qvel);
    if (massScale !== 1.0) {
      m.body_mass[bid] *= massScale;
      for (let k = 0; k < 3; k++) m.body_inertia[bid*3+k] *= massScale;
      engine.mj.mj_setConst(m, d);
      d.qpos.set(sq); d.qvel.set(sv);
    }
    if (fricScale !== 1.0) for (let i = 0; i < m.ngeom * 3; i++) m.geom_friction[i] *= fricScale;
    engine.forward();
  }

  core.reset();
  const obsBuf = new Float32Array(18), tBuf = new Float64Array(6);
  const sc = task === 'baseball' ? baseballSc : binSc;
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
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }

  const ev = sc.evaluateTrial(engine);
  const eJ = engine.metrics.mechanicalEnergyJ;
  const hJ = engine.metrics.handEnergyJ;
  if (massScale !== 1.0 || fricScale !== 1.0) {
    m.body_mass[bid] = origMass;
    for (let k = 0; k < 3; k++) m.body_inertia[bid*3+k] = origIn[k];
    engine.mj.mj_setConst(m, d);
    m.geom_friction.set(origFric);
  }

  const disc = ev.discrepancy;
  const parts = disc.fingerPartsContacted ?? 0;
  let fitness = 0;
  if (task === 'baseball') {
    const minDistM = (disc.minPocketDistCm ?? 100) / 100;
    const errM = (disc.taskErrorCm ?? 100) / 100;
    const holdS = disc.holdDurationS ?? 0;
    const endLoc = disc.endLocalOffsetCm ?? [99, 99, 99];
    const endM = Math.min(1, Math.hypot(endLoc[0], endLoc[1], endLoc[2]) / 100);
    fitness = -(28 * minDistM + 10 * errM + 12 * endM + 22 * Math.max(0, (disc.closureAtArrival ?? 0) - 0.28) + (disc.ballDropped ? 8 : 0) + 0.08 * eJ + 0.16 * hJ + 0.008 * Math.max(0, (disc.peakImpactForceN ?? 0) - 35))
      + 18 * Math.min(1, disc.postContactClosure ?? 0) * (parts > 0 ? 1 : 0.35) + 18 * (disc.insidePocketRatio ?? 0) + 2.8 * parts + (disc.opposingGripAchieved ? 14 : 0) + 40 * holdS + (disc.controlRollHeld ? 24 : 0) + (disc.caughtAndHeld ? 42 : 0);
  } else {
    const dBlueM = (disc.minPocketDistCm ?? 100) / 100;
    const liftM = Math.max(0, (disc.maxBlueLiftCm ?? 0) / 100);
    const distBinBM = (disc.blueToTargetBinCm ?? 100) / 100;
    fitness = -30 * dBlueM - 28 * Math.max(0, (disc.closureAtArrival ?? 0) - 0.28) + 14 * Math.min(1, disc.postContactClosure ?? 0) * (disc.blueBallPicked ? 1 : 0.15)
      + 5.2 * parts + (disc.blueBallPicked ? 26 : 0) + 150 * Math.min(0.20, liftM) + (disc.blueBallLifted ? 32 : 0) - 115 * distBinBM + (disc.blueBallPlacedInTargetBin ? 125 : 0)
      - (disc.redDistractorDisturbed ? 60 : 0) - (disc.ballDropped ? 20 : 0) - 0.04 * eJ - 0.08 * hJ;
  }
  return { success: ev.success, energyJ: eJ, handEnergyJ: hJ, fitness };
}

function evalSuite100(
  engine: MujocoEngine, task: TaskId, baseballSc: BaseballCatchScenario, binSc: BinPickAndPlaceScenario,
  core: Core, seeds: number[], refNomPass?: boolean[], refDrPass?: boolean[]
) {
  const nomPass: boolean[] = [], drPass: boolean[] = [];
  let nomE = 0, drE = 0;
  for (const s of seeds) {
    const rn = runEpisode(engine, task, baseballSc, binSc, core, s, {});
    nomPass.push(rn.success); nomE += rn.energyJ;
    const rd = runEpisode(engine, task, baseballSc, binSc, core, s, { severeDR: true });
    drPass.push(rd.success); drE += rd.energyJ;
  }
  const nomOk = nomPass.filter(Boolean).length, drOk = drPass.filter(Boolean).length;
  return {
    nomOk, nomPct: nomOk, nomCI: wilsonCI(nomOk, seeds.length), nomE: Number((nomE / seeds.length).toFixed(2)),
    drOk, drPct: drOk, drCI: wilsonCI(drOk, seeds.length), drE: Number((drE / seeds.length).toFixed(2)),
    pNomVsFull: refNomPass ? exactMcNemarP(refNomPass, nomPass) : 1.0,
    pDrVsFull: refDrPass ? exactMcNemarP(refDrPass, drPass) : 1.0,
    nomPass, drPass
  };
}

function trainFromScratch(
  engine: MujocoEngine, task: TaskId, baseballSc: BaseballCatchScenario, binSc: BinPickAndPlaceScenario,
  templateG: DigitalDnaGenome,
  arch: 'single_tau' | 'ctrnn' | 'no_l2',
  trainSeed: number,
  maxGens = 45
) {
  const rng = new FastRng(trainSeed * 919 + 37);
  const D = 696;
  const POP = 20;
  const pairs = POP / 2;
  const wClamp = arch === 'no_l2' ? 8.5 : 2.5;

  const meanVec = new Float64Array(D);
  for (let i = 0; i < D; i++) meanVec[i] = rng.gaussian() * (arch === 'no_l2' ? 0.35 : 0.14);
  const bOut = task === 'bin_sorting' ? [0, 0, -0.35, -1.35, 0, -0.65, 0, 0] : [0, 0, 0, 0, -0.25, -0.55, 0, 0];
  for (let i = 0; i < 8; i++) meanVec[D - 8 + i] = bOut[i];

  const tmpl: DigitalDnaGenome = JSON.parse(JSON.stringify(templateG));
  if (arch === 'single_tau') tmpl.weights.tau_m = Array(16).fill(0.002);

  const makeCore = (vec: Float64Array): Core =>
    arch === 'ctrnn' ? new StandardCtrnnCore(vec, 0.010) : new DnaCore(genomeFromVec(tmpl, vec), 'fp64');

  // Strictly disjoint validation anchor seeds (2001..2012, completely disjoint from 5001..5100 and 8001..8100!)
  const valSeeds = Array.from({ length: 10 }, (_, i) => (task === 'baseball' ? 2001 : 3001) + i);
  const sampleBatch = (gen: number) => [
    (task === 'baseball' ? 1000 : 4000) + ((gen * 7 + trainSeed * 13) % 500),
    (task === 'baseball' ? 1000 : 4000) + ((gen * 11 + trainSeed * 29 + 1) % 500),
    (task === 'baseball' ? 1000 : 4000) + ((gen * 17 + trainSeed * 43 + 2) % 500)
  ];

  const evalBatch = (vec: Float64Array, seeds: number[], useDR: boolean, regW: number) => {
    let sum = 0, ok = 0, l2 = 0;
    if (regW > 0) for (let i = 0; i < D; i++) l2 += vec[i] * vec[i];
    const core = makeCore(vec);
    for (let i = 0; i < seeds.length; i++) {
      const r = runEpisode(engine, task, baseballSc, binSc, core, seeds[i], { lightDR: useDR && i === seeds.length - 1 });
      if (r.success) ok++;
      sum += r.fitness;
    }
    return { score: sum / seeds.length - regW * l2, ok };
  };

  const rawU = new Float64Array(POP);
  let uSum = 0;
  for (let i = 0; i < POP; i++) { rawU[i] = Math.max(0, Math.log(POP / 2 + 1) - Math.log(i + 1)); uSum += rawU[i]; }
  for (let i = 0; i < POP; i++) rawU[i] = rawU[i] / uSum - 1 / POP;

  let sigma = arch === 'no_l2' ? 0.42 : 0.22;
  const lr = arch === 'no_l2' ? 0.16 : 0.085;
  const mAdam = new Float64Array(D), vAdam = new Float64Array(D);
  let bestValOk = -1, bestValScore = -1e9;
  let bestVec = Float64Array.from(meanVec);

  for (let gen = 1; gen <= maxGens; gen++) {
    const batch = sampleBatch(gen);
    const useDR = gen >= 12;
    const regW = arch === 'no_l2' ? 0.0 : (task === 'bin_sorting' && gen <= 15 ? 0.001 : 0.003);
    const epsList: Float64Array[] = [];
    const cands: { idx: number; score: number; vec: Float64Array }[] = [];

    for (let p = 0; p < pairs; p++) {
      const eps = new Float64Array(D);
      for (let j = 0; j < D; j++) eps[j] = rng.gaussian();
      epsList.push(eps);
      for (const sign of [1, -1]) {
        const vCand = new Float64Array(D);
        for (let j = 0; j < D; j++) vCand[j] = clamp(meanVec[j] + sign * sigma * eps[j], -wClamp, wClamp);
        const ev = evalBatch(vCand, batch, useDR, regW);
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
    const b1 = 0.85, b2 = 0.99;
    for (let j = 0; j < D; j++) {
      mAdam[j] = b1 * mAdam[j] + (1 - b1) * grad[j];
      vAdam[j] = b2 * vAdam[j] + (1 - b2) * grad[j] * grad[j];
      const mh = mAdam[j] / (1 - Math.pow(b1, gen));
      const vh = vAdam[j] / (1 - Math.pow(b2, gen));
      meanVec[j] = clamp(meanVec[j] + (lr * mh) / (Math.sqrt(vh) + 1e-8), -wClamp, wClamp);
    }
    if (gen % 5 === 0 || gen === maxGens) {
      for (const cand of [meanVec, cands[0].vec]) {
        const vv = evalBatch(cand, valSeeds, false, 0);
        if (vv.ok > bestValOk || (vv.ok === bestValOk && vv.score > bestValScore)) {
          bestValOk = vv.ok; bestValScore = vv.score; bestVec = Float64Array.from(cand);
        }
      }
      for (let j = 0; j < D; j++) meanVec[j] = 0.90 * meanVec[j] + 0.10 * bestVec[j];
    }
    sigma = Math.max(arch === 'no_l2' ? 0.12 : 0.055, sigma * 0.968);
  }
  return { bestVec, bestValOk, bestValScore, genome: arch === 'ctrnn' ? null : genomeFromVec(tmpl, bestVec) };
}

function auditReadoutMae(engine: MujocoEngine, task: TaskId, baseballSc: BaseballCatchScenario, binSc: BinPickAndPlaceScenario, g: DigitalDnaGenome) {
  const cF = new DnaCore(g, 'fp32');
  const cI = new DnaCore(g, 'w8a32');
  const seed = task === 'baseball' ? 5002 : 8001;
  setPerceptionNoiseSeed(seed * 31 + 7);
  if (task === 'baseball') {
    baseballSc.reset(engine, seed, { ...DEFAULT_DISTURBANCE, spinAccelY: 0.9, windDrag: 0.04, ballRestitution: 0.85 }, 2);
  } else {
    binSc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' });
    binSc.reset(engine, seed, { ...DEFAULT_DISTURBANCE }, 1);
  }
  cF.reset(); cI.reset();
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const sc = task === 'baseball' ? baseballSc : binSc;
  const noise = { posStdM: 0.015, velStdMs: 0.15 };
  let mae = 0, maxD = 0, cnt = 0;
  for (let s = 0; s < 600; s++) {
    const obs = sc.getObservation(engine);
    let act;
    if (task === 'baseball') {
      const enc = encodeBaseballSpatioPhysicalObs(obs, 0.855, obsB, noise);
      const oF = Float32Array.from(cF.step(obsB, engine.dt));
      const oI = cI.step(obsB, engine.dt);
      for (let k = 0; k < 8; k++) { const d = Math.abs(oF[k] - oI[k]); mae += d; if (d > maxD) maxD = d; cnt++; }
      act = decodeBaseballMotorReadout(obs, oF, GAINS, 0.855, tB, { projY: enc.projY, projZ: enc.projZ });
    } else {
      const enc = encodeBinSortingObs(obs, obsB, noise);
      const oF = Float32Array.from(cF.step(obsB, engine.dt));
      const oI = cI.step(obsB, engine.dt);
      for (let k = 0; k < 8; k++) { const d = Math.abs(oF[k] - oI[k]); mae += d; if (d > maxD) maxD = d; cnt++; }
      act = decodeBinSortingMotorReadout(obs, oF, GAINS, tB, enc);
    }
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }
  return { mae: Number((mae / cnt).toFixed(4)), maxDev: Number(maxD.toFixed(4)) };
}

// ============================================================================
// Main Runner (supports --task=baseball|bin_sorting and optional --shard=...)
// ============================================================================
const taskArg = (process.argv.find((a) => a.startsWith('--task='))?.slice(7) ?? 'baseball') as TaskId;
const shardArg = process.argv.find((a) => a.startsWith('--shard='))?.slice(8) ?? 'all';
const gensArg = Number(process.argv.find((a) => a.startsWith('--gens='))?.slice(7) ?? '35');
const engine = new MujocoEngine();
await engine.init();
const baseballSc = new BaseballCatchScenario();
const binSc = new BinPickAndPlaceScenario();

const baseG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', taskArg === 'baseball' ? 'dna_baseball.json' : 'dna_bin_sorting.json'), 'utf-8'));
const SEEDS_100 = Array.from({ length: 100 }, (_, i) => (taskArg === 'baseball' ? 5001 : 8001) + i);
const stripPass = (o: any) => { const { nomPass, drPass, ...rest } = o; return rest; };

if (shardArg === 'posthoc') {
  const fullRes = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(baseG, 'fp64'), SEEDS_100);
  const gSinglePost: DigitalDnaGenome = JSON.parse(JSON.stringify(baseG)); gSinglePost.weights.tau_m = Array(16).fill(0.002);
  const postSingleRes = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(gSinglePost, 'fp64'), SEEDS_100, fullRes.nomPass, fullRes.drPass);
  const gNoMem: DigitalDnaGenome = JSON.parse(JSON.stringify(baseG)); gNoMem.weights.W_mem = Array(128).fill(0);
  const postNoMemRes = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(gNoMem, 'fp64'), SEEDS_100, fullRes.nomPass, fullRes.drPass);
  const gZeroElig: DigitalDnaGenome = JSON.parse(JSON.stringify(baseG)); gZeroElig.weights.W_elig = Array(128).fill(0);
  const postZeroEligRes = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(gZeroElig, 'fp64'), SEEDS_100, fullRes.nomPass, fullRes.drPass);

  const l2RegQ = quantizeStats([baseG.weights.W_phys, baseG.weights.W_mem, baseG.weights.W_elig, baseG.weights.W_out]);
  const l2RegMae = auditReadoutMae(engine, taskArg, baseballSc, binSc, baseG);
  const l2RegFp32 = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(baseG, 'fp32'), SEEDS_100);
  const l2RegW8 = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(baseG, 'w8a32'), SEEDS_100, l2RegFp32.nomPass, l2RegFp32.drPass);

  fs.writeFileSync(path.join(OUT_DIR, `shard_${taskArg}_posthoc.json`), JSON.stringify({
    fullNomPass: fullRes.nomPass, fullDrPass: fullRes.drPass,
    posthocAblations_n100: {
      full_dna: stripPass(fullRes), posthoc_single_tau: stripPass(postSingleRes),
      posthoc_no_mem: stripPass(postNoMemRes), posthoc_zero_elig: stripPass(postZeroEligRes)
    },
    l2_regularized: { maxW: l2RegQ.maxW, maxWeightQuantErr: l2RegQ.maxErr, readoutMae500Hz: l2RegMae.mae, readoutMaxDev: l2RegMae.maxDev, fp32: stripPass(l2RegFp32), w8a32: stripPass(l2RegW8) }
  }, null, 2));
  console.log(`[SHARD DONE] ${taskArg}_posthoc | L2 max|W|=${l2RegQ.maxW}, max|dW|=${l2RegQ.maxErr}, MAE=${l2RegMae.mae}`);
  process.exit(0);
}

if (shardArg.startsWith('single_tau_') || shardArg.startsWith('ctrnn_') || shardArg === 'no_l2') {
  const arch = shardArg.startsWith('single_tau_') ? 'single_tau' : shardArg.startsWith('ctrnn_') ? 'ctrnn' : 'no_l2';
  const seedNum = shardArg === 'no_l2' ? 707 : Number(shardArg.split('_').pop());
  const tr = trainFromScratch(engine, taskArg, baseballSc, binSc, baseG, arch, seedNum, gensArg);
  if (arch === 'no_l2') {
    const noL2G = tr.genome!;
    const noL2Q = quantizeStats([noL2G.weights.W_phys, noL2G.weights.W_mem, noL2G.weights.W_elig, noL2G.weights.W_out]);
    const noL2Mae = auditReadoutMae(engine, taskArg, baseballSc, binSc, noL2G);
    const noL2Fp32 = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(noL2G, 'fp32'), SEEDS_100);
    const noL2W8 = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(noL2G, 'w8a32'), SEEDS_100, noL2Fp32.nomPass, noL2Fp32.drPass);
    fs.writeFileSync(path.join(OUT_DIR, `shard_${taskArg}_no_l2.json`), JSON.stringify({
      maxW: noL2Q.maxW, maxWeightQuantErr: noL2Q.maxErr, readoutMae500Hz: noL2Mae.mae, readoutMaxDev: noL2Mae.maxDev,
      fp32: stripPass(noL2Fp32), w8a32: stripPass(noL2W8), valOk: tr.bestValOk
    }, null, 2));
    console.log(`[SHARD DONE] ${taskArg}_no_l2 | max|W|=${noL2Q.maxW}, max|dW|=${noL2Q.maxErr}, MAE=${noL2Mae.mae}, FP32=${noL2Fp32.nomPct}%/${noL2Fp32.drPct}% -> W8A32=${noL2W8.nomPct}%/${noL2W8.drPct}%`);
  } else {
    const core: Core = arch === 'ctrnn' ? new StandardCtrnnCore(tr.bestVec, 0.010) : new DnaCore(tr.genome!, 'fp64');
    const ev = evalSuite100(engine, taskArg, baseballSc, binSc, core, SEEDS_100);
    fs.writeFileSync(path.join(OUT_DIR, `shard_${taskArg}_${shardArg}.json`), JSON.stringify({
      trainSeed: seedNum, valOk: tr.bestValOk, valScore: Number(tr.bestValScore.toFixed(1)),
      ...ev
    }, null, 2));
    console.log(`[SHARD DONE] ${taskArg}_${shardArg} | val=${tr.bestValOk}/10 | Nom=${ev.nomPct}% (${ev.nomE}J) | SevDR=${ev.drPct}% (${ev.drE}J)`);
  }
  process.exit(0);
}

console.log(`=== ROUND 3 ABLATION SUITE [${taskArg.toUpperCase()}] (n=100 unseen seeds) ===`);

// 1. Post-hoc ablations on n = 100
const fullRes = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(baseG, 'fp64'), SEEDS_100);
console.log(`  [Full DNA (N=16,M=8)]         Nom=${fullRes.nomPct}% (${fullRes.nomE}J) | SevDR=${fullRes.drPct}% (${fullRes.drE}J)`);

const gSinglePost: DigitalDnaGenome = JSON.parse(JSON.stringify(baseG));
gSinglePost.weights.tau_m = Array(16).fill(0.002);
const postSingleRes = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(gSinglePost, 'fp64'), SEEDS_100, fullRes.nomPass, fullRes.drPass);
console.log(`  [Post-hoc Single-tau (2ms)]   Nom=${postSingleRes.nomPct}% (${postSingleRes.nomE}J, p=${postSingleRes.pNomVsFull}) | SevDR=${postSingleRes.drPct}% (${postSingleRes.drE}J, p=${postSingleRes.pDrVsFull})`);

const gNoMem: DigitalDnaGenome = JSON.parse(JSON.stringify(baseG));
gNoMem.weights.W_mem = Array(128).fill(0);
const postNoMemRes = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(gNoMem, 'fp64'), SEEDS_100, fullRes.nomPass, fullRes.drPass);
console.log(`  [Post-hoc Memory-less (M=0)]  Nom=${postNoMemRes.nomPct}% (${postNoMemRes.nomE}J, p=${postNoMemRes.pNomVsFull}) | SevDR=${postNoMemRes.drPct}% (${postNoMemRes.drE}J, p=${postNoMemRes.pDrVsFull})`);

const gZeroElig: DigitalDnaGenome = JSON.parse(JSON.stringify(baseG));
gZeroElig.weights.W_elig = Array(128).fill(0);
const postZeroEligRes = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(gZeroElig, 'fp64'), SEEDS_100, fullRes.nomPass, fullRes.drPass);
console.log(`  [Post-hoc Zero Elig (Wel=0)]  Nom=${postZeroEligRes.nomPct}% (${postZeroEligRes.nomE}J, p=${postZeroEligRes.pNomVsFull}) | SevDR=${postZeroEligRes.drPct}% (${postZeroEligRes.drE}J, p=${postZeroEligRes.pDrVsFull})`);

// 2. From-Scratch Single-Timescale DNA (3 seeds)
const scratchSingleSeeds = [101, 202, 303];
const scratchSingleRuns: any[] = [];
for (const ts of scratchSingleSeeds) {
  const tr = trainFromScratch(engine, taskArg, baseballSc, binSc, baseG, 'single_tau', ts, 45);
  const ev = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(tr.genome!, 'fp64'), SEEDS_100, fullRes.nomPass, fullRes.drPass);
  scratchSingleRuns.push({ trainSeed: ts, valOk: tr.bestValOk, valScore: Number(tr.bestValScore.toFixed(1)), nomPct: ev.nomPct, nomCI: ev.nomCI, nomE: ev.nomE, drPct: ev.drPct, drCI: ev.drCI, drE: ev.drE, pNomVsFull: ev.pNomVsFull, pDrVsFull: ev.pDrVsFull });
  console.log(`  [From-Scratch Single-tau s=${ts}] val=${tr.bestValOk}/10 | Nom=${ev.nomPct}% (${ev.nomE}J, p=${ev.pNomVsFull}) | SevDR=${ev.drPct}% (${ev.drE}J, p=${ev.pDrVsFull})`);
}

// 3. Matched-Parameter Standard CTRNN (712 active params, uniform tau=10ms, NO h_t, 3 seeds)
const ctrnnSeeds = [101, 202, 303];
const ctrnnRuns: any[] = [];
for (const ts of ctrnnSeeds) {
  const tr = trainFromScratch(engine, taskArg, baseballSc, binSc, baseG, 'ctrnn', ts, 45);
  const ev = evalSuite100(engine, taskArg, baseballSc, binSc, new StandardCtrnnCore(tr.bestVec, 0.010), SEEDS_100, fullRes.nomPass, fullRes.drPass);
  ctrnnRuns.push({ trainSeed: ts, valOk: tr.bestValOk, valScore: Number(tr.bestValScore.toFixed(1)), nomPct: ev.nomPct, nomCI: ev.nomCI, nomE: ev.nomE, drPct: ev.drPct, drCI: ev.drCI, drE: ev.drE, pNomVsFull: ev.pNomVsFull, pDrVsFull: ev.pDrVsFull });
  console.log(`  [Matched CTRNN (712p) s=${ts}]    val=${tr.bestValOk}/10 | Nom=${ev.nomPct}% (${ev.nomE}J, p=${ev.pNomVsFull}) | SevDR=${ev.drPct}% (${ev.drE}J, p=${ev.pDrVsFull})`);
}

// 4. L2 Regularization (lambda = 0 vs lambda > 0) Quantization Co-Design Ablation
const l2RegQ = quantizeStats([baseG.weights.W_phys, baseG.weights.W_mem, baseG.weights.W_elig, baseG.weights.W_out]);
const l2RegMae = auditReadoutMae(engine, taskArg, baseballSc, binSc, baseG);
const l2RegFp32 = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(baseG, 'fp32'), SEEDS_100);
const l2RegW8 = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(baseG, 'w8a32'), SEEDS_100, l2RegFp32.nomPass, l2RegFp32.drPass);

const noL2Tr = trainFromScratch(engine, taskArg, baseballSc, binSc, baseG, 'no_l2', 707, 45);
const noL2G = noL2Tr.genome!;
const noL2Q = quantizeStats([noL2G.weights.W_phys, noL2G.weights.W_mem, noL2G.weights.W_elig, noL2G.weights.W_out]);
const noL2Mae = auditReadoutMae(engine, taskArg, baseballSc, binSc, noL2G);
const noL2Fp32 = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(noL2G, 'fp32'), SEEDS_100);
const noL2W8 = evalSuite100(engine, taskArg, baseballSc, binSc, new DnaCore(noL2G, 'w8a32'), SEEDS_100, noL2Fp32.nomPass, noL2Fp32.drPass);

console.log(`  [L2 Reg (lambda>0)]  max|W|=${l2RegQ.maxW} | max|dW|=${l2RegQ.maxErr} | MAE=${l2RegMae.mae} | FP32=${l2RegFp32.nomPct}%/${l2RegFp32.drPct}% -> W8A32=${l2RegW8.nomPct}%/${l2RegW8.drPct}%`);
console.log(`  [No-L2 (lambda=0)]   max|W|=${noL2Q.maxW} | max|dW|=${noL2Q.maxErr} | MAE=${noL2Mae.mae} | FP32=${noL2Fp32.nomPct}%/${noL2Fp32.drPct}% -> W8A32=${noL2W8.nomPct}%/${noL2W8.drPct}%`);

const summarize3 = (runs: any[]) => {
  const mean = (arr: number[]) => Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(1));
  const sd = (arr: number[]) => { const m = arr.reduce((a, b) => a + b, 0) / arr.length; return Number(Math.sqrt(arr.reduce((a, b) => a + (b - m) ** 2, 0) / arr.length).toFixed(1)); };
  const best = [...runs].sort((a, b) => (b.valOk - a.valOk) || (b.valScore - a.valScore))[0];
  return {
    runs,
    valSelectedBest: best,
    meanNomPct: mean(runs.map((r) => r.nomPct)), sdNomPct: sd(runs.map((r) => r.nomPct)),
    meanNomE: mean(runs.map((r) => r.nomE)),
    meanDrPct: mean(runs.map((r) => r.drPct)), sdDrPct: sd(runs.map((r) => r.drPct)),
    meanDrE: mean(runs.map((r) => r.drE))
  };
};

const report = {
  generatedAt: new Date().toISOString(),
  task: taskArg,
  nUnseen: 100,
  posthocAblations_n100: {
    full_dna: stripPass(fullRes),
    posthoc_single_tau: stripPass(postSingleRes),
    posthoc_no_mem: stripPass(postNoMemRes),
    posthoc_zero_elig: stripPass(postZeroEligRes)
  },
  fromScratchSingleTau_3seed_n100: summarize3(scratchSingleRuns),
  matchedCtrnn712p_3seed_n100: summarize3(ctrnnRuns),
  l2QuantizationCoDesign_n100: {
    l2_regularized: { maxW: l2RegQ.maxW, maxWeightQuantErr: l2RegQ.maxErr, readoutMae500Hz: l2RegMae.mae, readoutMaxDev: l2RegMae.maxDev, fp32: stripPass(l2RegFp32), w8a32: stripPass(l2RegW8) },
    no_l2_lambda0: { maxW: noL2Q.maxW, maxWeightQuantErr: noL2Q.maxErr, readoutMae500Hz: noL2Mae.mae, readoutMaxDev: noL2Mae.maxDev, fp32: stripPass(noL2Fp32), w8a32: stripPass(noL2W8) }
  }
};

const outPath = path.join(OUT_DIR, `round3_ablation_${taskArg}.json`);
fs.writeFileSync(outPath, JSON.stringify(report, null, 2));
console.log(`[SAVED] ${outPath}`);
process.exit(0);
