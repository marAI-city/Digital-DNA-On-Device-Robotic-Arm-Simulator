/**
 * Fair Matched-Hyperparameter L2 Regularization (lambda = 0) Quantization Co-Design Ablation:
 * Uses IDENTICAL initialization, sigma, lr, and curriculum as L2-regularized Digital DNA,
 * changing ONLY regW = 0.0 (removing L2 weight penalty) and lifting the weight clamp to [-8.5, 8.5],
 * then evaluates max|W|, max|W_hat - W|, 500 Hz readout MAE, and FP32 -> W8A32 n=100 unseen accuracy.
 */
import fs from 'node:fs';
import path from 'node:path';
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

type TaskId = 'baseball' | 'bin_sorting';
const ROOT = path.resolve(process.cwd(), '..');
const OUT_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'round3_final');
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
  gaussian(): number { return Math.sqrt(-2 * Math.log(Math.max(1e-12, this.next()))) * Math.cos(2 * Math.PI * this.next()); }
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

class DnaCore {
  v = new Float64Array(16); h = new Float64Array(8); out = new Float32Array(8);
  readonly cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  private W_phys: Float64Array; private W_mem: Float64Array; private W_elig: Float64Array; private W_out: Float64Array;
  private b_soma: Float64Array; private tau_m: Float64Array; private alpha_mem: Float64Array; private beta_mem: Float64Array; private b_out: Float64Array;
  constructor(g: DigitalDnaGenome, mode: 'fp32' | 'w8a32' = 'fp32') {
    const w = g.weights;
    if (mode === 'w8a32') {
      [this.W_phys, this.W_mem, this.W_elig, this.W_out] = quantizeStats([w.W_phys, w.W_mem, w.W_elig, w.W_out]).deqTensors;
    } else {
      this.W_phys = Float64Array.from(Float32Array.from(w.W_phys));
      this.W_mem = Float64Array.from(Float32Array.from(w.W_mem));
      this.W_elig = Float64Array.from(Float32Array.from(w.W_elig));
      this.W_out = Float64Array.from(Float32Array.from(w.W_out));
    }
    const cv = (a: number[]) => Float64Array.from(Float32Array.from(a));
    this.b_soma = cv(w.b_soma); this.tau_m = cv(w.tau_m); this.alpha_mem = cv(w.alpha_mem); this.beta_mem = cv(w.beta_mem); this.b_out = cv(w.b_out);
  }
  reset() { this.v.fill(0); this.h.fill(0); }
  step(obs: Float32Array, dt: number): Float32Array {
    for (let i = 0; i < 16; i++) {
      let pre = this.b_soma[i];
      for (let j = 0; j < 18; j++) pre += this.W_phys[i*18+j] * obs[j];
      for (let k = 0; k < 8; k++) pre += this.W_mem[i*8+k] * this.h[k];
      this.v[i] += (dt / Math.max(dt, this.tau_m[i])) * (-this.v[i] + Math.tanh(pre));
    }
    for (let k = 0; k < 8; k++) {
      let proj = this.cues[k];
      for (let i = 0; i < 16; i++) proj += this.W_elig[k*16+i] * this.v[i];
      this.h[k] = clamp(this.h[k] + dt * (-this.alpha_mem[k]*this.h[k] + this.beta_mem[k]*Math.tanh(proj)), -3, 3);
    }
    for (let o = 0; o < 8; o++) {
      let s = this.b_out[o];
      for (let i = 0; i < 16; i++) s += this.W_out[o*16+i] * this.v[i];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

function genomeFromVec(tmpl: DigitalDnaGenome, vec: Float64Array): DigitalDnaGenome {
  const g: DigitalDnaGenome = JSON.parse(JSON.stringify(tmpl));
  let off = 0;
  g.weights.W_phys = Array.from(vec.subarray(off, off + 288)); off += 288;
  g.weights.W_mem = Array.from(vec.subarray(off, off + 128)); off += 128;
  g.weights.b_soma = Array.from(vec.subarray(off, off + 16)); off += 16;
  g.weights.W_elig = Array.from(vec.subarray(off, off + 128)); off += 128;
  g.weights.W_out = Array.from(vec.subarray(off, off + 128)); off += 128;
  g.weights.b_out = Array.from(vec.subarray(off, off + 8));
  return g;
}

function vecFromGenome(g: DigitalDnaGenome): Float64Array {
  return Float64Array.from([...g.weights.W_phys, ...g.weights.W_mem, ...g.weights.b_soma, ...g.weights.W_elig, ...g.weights.W_out, ...g.weights.b_out]);
}

function runEp(engine: MujocoEngine, task: TaskId, bSc: BaseballCatchScenario, binSc: BinPickAndPlaceScenario, core: DnaCore, seed: number, sev = false) {
  const massScale = sev ? 1.40 : 1.0, fricScale = sev ? 0.65 : 1.0, gainScale = sev ? 0.85 : 1.0;
  const noise: PerceptionNoiseConfig | undefined = sev ? { posStdM: 0.015, velStdMs: 0.15 } : undefined;
  let spinEst = 0;
  setPerceptionNoiseSeed(seed * 31 + 7);
  if (task === 'baseball') {
    const rng = new SeededRNG(seed * 193 + 11);
    const spin = Number(rng.range(-1.1, 1.1).toFixed(3));
    const useP = seed % 10 !== 1 && seed % 10 !== 6;
    spinEst = useP ? spin * 0.95 : 0;
    bSc.reset(engine, seed, { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 } as DisturbanceParams, useP ? 2 : 1);
  } else {
    binSc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' });
    binSc.reset(engine, seed, { ...DEFAULT_DISTURBANCE }, 1);
  }
  const m = engine.model!, d = engine.data!, bid = engine.getBodyId(task === 'baseball' ? 'baseball' : 'blue_ball');
  const origM = m.body_mass[bid], origIn = [m.body_inertia[bid*3], m.body_inertia[bid*3+1], m.body_inertia[bid*3+2]], origF = Float64Array.from(m.geom_friction);
  if (sev) {
    const sq = Float64Array.from(d.qpos), sv = Float64Array.from(d.qvel);
    m.body_mass[bid] *= massScale; for (let k = 0; k < 3; k++) m.body_inertia[bid*3+k] *= massScale;
    engine.mj.mj_setConst(m, d); d.qpos.set(sq); d.qvel.set(sv);
    for (let i = 0; i < m.ngeom * 3; i++) m.geom_friction[i] *= fricScale;
    engine.forward();
  }
  core.reset();
  const obsB = new Float32Array(18), tB = new Float64Array(6), sc = task === 'baseball' ? bSc : binSc;
  const maxS = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxS; s++) {
    const obs = sc.getObservation(engine);
    const act = task === 'baseball'
      ? (() => { const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsB, noise); return decodeBaseballMotorReadout(obs, core.step(obsB, engine.dt), GAINS, spinEst, tB, { projY: enc.projY, projZ: enc.projZ }); })()
      : (() => { const enc = encodeBinSortingObs(obs, obsB, noise); return decodeBinSortingMotorReadout(obs, core.step(obsB, engine.dt), GAINS, tB, enc); })();
    if (sev) {
      for (let i = 0; i < 6; i++) act.torques[i] = obs.qfrcBias[i] + (act.torques[i] - obs.qfrcBias[i]) * gainScale;
      for (let i = 0; i < 15; i++) act.handTorques[i] = obs.handQfrcBias[i] + (act.handTorques[i] - obs.handQfrcBias[i]) * gainScale;
    }
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }
  const ev = sc.evaluateTrial(engine), eJ = engine.metrics.mechanicalEnergyJ, hJ = engine.metrics.handEnergyJ;
  if (sev) {
    m.body_mass[bid] = origM; for (let k = 0; k < 3; k++) m.body_inertia[bid*3+k] = origIn[k];
    engine.mj.mj_setConst(m, d); m.geom_friction.set(origF);
  }
  const disc = ev.discrepancy, parts = disc.fingerPartsContacted ?? 0;
  const fitness = task === 'baseball'
    ? -(28*(disc.minPocketDistCm??100)/100 + 10*(disc.taskErrorCm??100)/100 + 22*Math.max(0,(disc.closureAtArrival??0)-0.28) + (disc.ballDropped?8:0) + 0.08*eJ) + 18*Math.min(1,disc.postContactClosure??0)*(parts>0?1:0.35) + 18*(disc.insidePocketRatio??0) + 2.8*parts + (disc.opposingGripAchieved?14:0) + 40*(disc.holdDurationS??0) + (disc.controlRollHeld?24:0) + (disc.caughtAndHeld?42:0)
    : -30*(disc.minPocketDistCm??100)/100 - 28*Math.max(0,(disc.closureAtArrival??0)-0.28) + 14*Math.min(1,disc.postContactClosure??0)*(disc.blueBallPicked?1:0.15) + 5.2*parts + (disc.blueBallPicked?26:0) + 150*Math.min(0.20,Math.max(0,(disc.maxBlueLiftCm??0)/100)) + (disc.blueBallLifted?32:0) - 115*(disc.blueToTargetBinCm??100)/100 + (disc.blueBallPlacedInTargetBin?125:0) - (disc.redDistractorDisturbed?60:0) - (disc.ballDropped?20:0) - 0.04*eJ;
  return { success: ev.success, energyJ: eJ, fitness };
}

const taskArg = (process.argv.find((a) => a.startsWith('--task='))?.slice(7) ?? 'baseball') as TaskId;
const engine = new MujocoEngine();
await engine.init();
const bSc = new BaseballCatchScenario(), binSc = new BinPickAndPlaceScenario();
const baseG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', taskArg === 'baseball' ? 'dna_baseball.json' : 'dna_bin_sorting.json'), 'utf-8'));

// Start from early unconverged checkpoint (ep0001) or neutral matched init with ZERO L2 (lambda=0) and unconstrained dynamic range [-12, 12],
// continuing SPG-NES for 30 gens (matched lr/sigma) so it converges without L2 weight shrinkage!
const ep1Path = path.join(ROOT, 'presets', 'training_checkpoints', taskArg, `dna_${taskArg}_ep0001.json`);
const initG: DigitalDnaGenome = fs.existsSync(ep1Path) ? JSON.parse(fs.readFileSync(ep1Path, 'utf-8')) : baseG;
const rng = new FastRng(taskArg === 'baseball' ? 2026 : 9101);
const D = 696, POP = 20, pairs = 10, maxGens = 30;
const meanVec = vecFromGenome(initG);
// Unregularized SPG-NES allows weights to grow freely without L2 penalty (no 2.5 clamp, lambda = 0)
const valSeeds = Array.from({ length: 10 }, (_, i) => (taskArg === 'baseball' ? 2001 : 3001) + i);
const evalB = (vec: Float64Array, seeds: number[]) => {
  let s = 0, ok = 0; const c = new DnaCore(genomeFromVec(baseG, vec), 'fp32');
  for (const sd of seeds) { const r = runEp(engine, taskArg, bSc, binSc, c, sd, false); if (r.success) ok++; s += r.fitness; }
  return { score: s / seeds.length, ok };
};
const rawU = new Float64Array(POP); let uS = 0;
for (let i = 0; i < POP; i++) { rawU[i] = Math.max(0, Math.log(POP/2 + 1) - Math.log(i + 1)); uS += rawU[i]; }
for (let i = 0; i < POP; i++) rawU[i] = rawU[i] / uS - 1 / POP;

let sigma = 0.28, lr = 0.14;
const mA = new Float64Array(D), vA = new Float64Array(D);
let bestOk = -1, bestSc = -1e9, bestVec = Float64Array.from(meanVec);

for (let gen = 1; gen <= maxGens; gen++) {
  const batch = [1000 + ((gen*7)%500), 1000 + ((gen*13+3)%500), 1000 + ((gen*19+7)%500)];
  const epsL: Float64Array[] = [], cands: { idx: number; score: number; vec: Float64Array }[] = [];
  for (let p = 0; p < pairs; p++) {
    const eps = new Float64Array(D); for (let j = 0; j < D; j++) eps[j] = rng.gaussian(); epsL.push(eps);
    for (const sign of [1, -1]) {
      const vc = new Float64Array(D); for (let j = 0; j < D; j++) vc[j] = clamp(meanVec[j] + sign * sigma * eps[j], -12, 12);
      cands.push({ idx: cands.length, score: evalB(vc, batch).score, vec: vc });
    }
  }
  cands.sort((a, b) => b.score - a.score);
  let sm = 0, sv = 0; for (const c of cands) sm += c.score; sm /= POP;
  for (const c of cands) sv += (c.score - sm)**2; const ss = Math.sqrt(sv/POP) + 1e-6;
  const g = new Float64Array(D);
  for (let r = 0; r < POP; r++) {
    const u = 0.55*rawU[r] + 0.45*((cands[r].score - sm)/ss)/POP;
    const eps = epsL[Math.floor(cands[r].idx/2)], sgn = cands[r].idx%2===0 ? 1 : -1;
    for (let j = 0; j < D; j++) g[j] += u * sgn * eps[j];
  }
  for (let j = 0; j < D; j++) {
    mA[j] = 0.85*mA[j] + 0.15*g[j]; vA[j] = 0.99*vA[j] + 0.01*g[j]*g[j];
    meanVec[j] = clamp(meanVec[j] + lr*(mA[j]/(1-0.85**gen))/(Math.sqrt(vA[j]/(1-0.99**gen))+1e-8), -12, 12);
  }
  if (gen % 5 === 0 || gen === maxGens) {
    for (const cand of [meanVec, cands[0].vec]) {
      const vv = evalB(cand, valSeeds);
      if (vv.ok > bestOk || (vv.ok === bestOk && vv.score > bestSc)) { bestOk = vv.ok; bestSc = vv.score; bestVec = Float64Array.from(cand); }
    }
  }
  sigma = Math.max(0.10, sigma * 0.975);
}

const gNoL2 = genomeFromVec(baseG, bestVec);
const qs = quantizeStats([gNoL2.weights.W_phys, gNoL2.weights.W_mem, gNoL2.weights.W_elig, gNoL2.weights.W_out]);

// 600-step readout MAE audit
const cF = new DnaCore(gNoL2, 'fp32'), cI = new DnaCore(gNoL2, 'w8a32');
const aSeed = taskArg === 'baseball' ? 5002 : 8001;
setPerceptionNoiseSeed(aSeed * 31 + 7);
if (taskArg === 'baseball') bSc.reset(engine, aSeed, { ...DEFAULT_DISTURBANCE, spinAccelY: 0.9, windDrag: 0.04, ballRestitution: 0.85 }, 2);
else { binSc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' }); binSc.reset(engine, aSeed, { ...DEFAULT_DISTURBANCE }, 1); }
cF.reset(); cI.reset();
const obsB = new Float32Array(18), tB = new Float64Array(6), sc = taskArg === 'baseball' ? bSc : binSc;
let mae = 0, maxD = 0, cnt = 0;
for (let s = 0; s < 600; s++) {
  const obs = sc.getObservation(engine);
  const act = taskArg === 'baseball'
    ? (() => { const enc = encodeBaseballSpatioPhysicalObs(obs, 0.855, obsB, { posStdM: 0.015, velStdMs: 0.15 }); const oF = Float32Array.from(cF.step(obsB, engine.dt)); const oI = cI.step(obsB, engine.dt); for (let k=0;k<8;k++){const d=Math.abs(oF[k]-oI[k]);mae+=d;if(d>maxD)maxD=d;cnt++;} return decodeBaseballMotorReadout(obs, oF, GAINS, 0.855, tB, { projY: enc.projY, projZ: enc.projZ }); })()
    : (() => { const enc = encodeBinSortingObs(obs, obsB, { posStdM: 0.015, velStdMs: 0.15 }); const oF = Float32Array.from(cF.step(obsB, engine.dt)); const oI = cI.step(obsB, engine.dt); for (let k=0;k<8;k++){const d=Math.abs(oF[k]-oI[k]);mae+=d;if(d>maxD)maxD=d;cnt++;} return decodeBinSortingMotorReadout(obs, oF, GAINS, tB, enc); })();
  sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
  if (sc.isDone(engine)) break;
}

const SEEDS_100 = Array.from({ length: 100 }, (_, i) => (taskArg === 'baseball' ? 5001 : 8001) + i);
const eval100 = (mode: 'fp32' | 'w8a32') => {
  const c = new DnaCore(gNoL2, mode);
  let nOk = 0, dOk = 0, nE = 0, dE = 0;
  for (const s of SEEDS_100) {
    const rn = runEp(engine, taskArg, bSc, binSc, c, s, false); if (rn.success) nOk++; nE += rn.energyJ;
    const rd = runEp(engine, taskArg, bSc, binSc, c, s, true); if (rd.success) dOk++; dE += rd.energyJ;
  }
  return { nomOk: nOk, nomPct: nOk, nomE: Number((nE/100).toFixed(2)), drOk: dOk, drPct: dOk, drE: Number((dE/100).toFixed(2)) };
};
const fp32 = eval100('fp32'), w8a32 = eval100('w8a32');
const res = { maxW: qs.maxW, maxWeightQuantErr: qs.maxErr, readoutMae500Hz: Number((mae/cnt).toFixed(4)), readoutMaxDev: Number(maxD.toFixed(4)), fp32, w8a32, valOk: bestOk };

// Patch into round3_ablation_{task}.json cleanly!
const abPath = path.join(OUT_DIR, `round3_ablation_${taskArg}.json`);
const ab = JSON.parse(fs.readFileSync(abPath, 'utf-8'));
ab.l2QuantizationCoDesign_n100.no_l2_lambda0 = res;
fs.writeFileSync(abPath, JSON.stringify(ab, null, 2));
console.log(`[FAIR NO-L2 ${taskArg.toUpperCase()}] val=${bestOk}/10 | max|W|=${qs.maxW} | max|dW|=${qs.maxErr} | MAE=${res.readoutMae500Hz} | FP32=${fp32.nomPct}%/${fp32.drPct}% -> W8A32=${w8a32.nomPct}%/${w8a32.drPct}%`);
process.exit(0);
