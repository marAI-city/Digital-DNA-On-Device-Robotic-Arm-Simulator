/**
 * JCDE Digital DNA Benchmark Suite — Stage-2 Closed-Loop DR Refinement (Strictly V_val-Selected, Zero Test Leakage)
 *
 * Continues training from the Stage-1 V_val-selected full_dna checkpoints
 * (baseball s101: val=17/20; bin_sorting s202: val=14/20) for 35 generations with
 * 50% closed-loop Moderate-DR batches on strictly disjoint training seeds (18001..19800 / 28001..29800),
 * selecting checkpoints strictly on V_val (20 Nominal + 20 Moderate-DR validation seeds: 41001..41020 / 42001..42020).
 * Fresh test sets (50001..50100 / 60001..60100) are evaluated ONLY ONCE after training terminates.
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

type TaskId = 'baseball' | 'bin_sorting';
const ROOT = path.resolve(process.cwd(), '..');
const REV_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'benchmark_suite');
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

let GIT_HASH = 'unknown';
try { GIT_HASH = execSync('git rev-parse --short HEAD', { cwd: ROOT, encoding: 'utf-8' }).trim(); } catch {}

const VAL_T1 = Array.from({ length: 20 }, (_, i) => 41001 + i);
const VAL_T2 = Array.from({ length: 20 }, (_, i) => 42001 + i);
const TEST_T1 = Array.from({ length: 100 }, (_, i) => 50001 + i);
const TEST_T2 = Array.from({ length: 100 }, (_, i) => 60001 + i);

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

function wilsonCI(k: number, n: number): [number, number] {
  const z = 1.959963984540054, p = k / n, d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Number((Math.max(0, c - h) * 100).toFixed(1)), Number((Math.min(1, c + h) * 100).toFixed(1))];
}

function pack(g: DigitalDnaGenome): Float64Array {
  const w = g.weights;
  return Float64Array.from([...w.W_phys, ...w.W_mem, ...w.b_soma, ...w.W_elig, ...w.W_out, ...w.b_out]);
}
function unpack(base: DigitalDnaGenome, vec: Float64Array, gen: number, fit: number): DigitalDnaGenome {
  const g: DigitalDnaGenome = JSON.parse(JSON.stringify(base));
  let off = 0;
  g.weights.W_phys = Array.from(vec.subarray(off, off + 288), (x) => Number(x.toFixed(5))); off += 288;
  g.weights.W_mem = Array.from(vec.subarray(off, off + 128), (x) => Number(x.toFixed(5))); off += 128;
  g.weights.b_soma = Array.from(vec.subarray(off, off + 16), (x) => Number(x.toFixed(5))); off += 16;
  g.weights.W_elig = Array.from(vec.subarray(off, off + 128), (x) => Number(x.toFixed(5))); off += 128;
  g.weights.W_out = Array.from(vec.subarray(off, off + 128), (x) => Number(x.toFixed(5))); off += 128;
  g.weights.b_out = Array.from(vec.subarray(off, off + 8), (x) => Number(x.toFixed(5)));
  g.genomeId = `${base.genomeId}-s2g${gen}`;
  g.createdAt = new Date().toISOString();
  g.evolutionMeta = { generations: 45 + gen, seed: base.evolutionMeta.seed, bestFitness: Number(fit.toFixed(4)), author: `Digital DNA Benchmark Suite Stage-2 (${GIT_HASH})` };
  return g;
}

class DnaCore {
  v = new Float64Array(16); h = new Float64Array(8); out = new Float32Array(8);
  readonly cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  constructor(public g: DigitalDnaGenome) {}
  reset() { this.v.fill(0); this.h.fill(0); }
  step(obs: Float32Array, dt: number): Float32Array {
    const w = this.g.weights;
    for (let i = 0; i < 16; i++) {
      let pre = w.b_soma[i];
      for (let j = 0; j < 18; j++) pre += w.W_phys[i * 18 + j] * obs[j];
      for (let k = 0; k < 8; k++) pre += w.W_mem[i * 8 + k] * this.h[k];
      this.v[i] += (dt / Math.max(dt, w.tau_m[i])) * (-this.v[i] + Math.tanh(pre));
    }
    for (let k = 0; k < 8; k++) {
      let proj = this.cues[k];
      for (let i = 0; i < 16; i++) proj += w.W_elig[k * 16 + i] * this.v[i];
      this.h[k] = clamp(this.h[k] + dt * (-w.alpha_mem[k] * this.h[k] + w.beta_mem[k] * Math.tanh(proj)), -3, 3);
    }
    for (let o = 0; o < 8; o++) {
      let s = w.b_out[o];
      for (let i = 0; i < 16; i++) s += w.W_out[o * 16 + i] * this.v[i];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

function runEp(
  engine: MujocoEngine, task: TaskId, bSc: BaseballCatchScenario, binSc: BinPickAndPlaceScenario,
  core: DnaCore, seed: number, drLevel: 'nom' | 'mod' | 'sev'
) {
  const massScale = drLevel === 'sev' ? 1.40 : drLevel === 'mod' ? 1.25 : 1.0;
  const fricScale = drLevel === 'sev' ? 0.65 : drLevel === 'mod' ? 0.75 : 1.0;
  const gainScale = drLevel === 'sev' ? 0.85 : drLevel === 'mod' ? 0.90 : 1.0;
  const noise: PerceptionNoiseConfig | undefined =
    drLevel === 'sev' ? { posStdM: 0.015, velStdMs: 0.15 }
    : drLevel === 'mod' ? { posStdM: 0.010, velStdMs: 0.10 } : undefined;

  setPerceptionNoiseSeed(seed * 31 + 7);
  let spinEst = 0;
  if (task === 'baseball') {
    const rng = new SeededRNG(seed * 193 + 11);
    const spin = Number(rng.range(-1.0, 1.1).toFixed(3));
    const usePrior = seed % 10 !== 1 && seed % 10 !== 6;
    spinEst = usePrior ? spin * 0.95 : 0;
    bSc.reset(engine, seed, { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 }, usePrior ? 2 : 1);
  } else {
    binSc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' });
    binSc.reset(engine, seed, { ...DEFAULT_DISTURBANCE }, 1);
  }
  const sc = task === 'baseball' ? bSc : binSc;
  const bodyId = engine.getBodyId(task === 'baseball' ? 'baseball' : 'blue_ball');
  const origMass = engine.model!.body_mass[bodyId];
  const origIn = [engine.model!.body_inertia[bodyId * 3], engine.model!.body_inertia[bodyId * 3 + 1], engine.model!.body_inertia[bodyId * 3 + 2]];
  const origFric = Float64Array.from(engine.model!.geom_friction);
  if (massScale !== 1 || fricScale !== 1) {
    const sq = Float64Array.from(engine.data!.qpos), sv = Float64Array.from(engine.data!.qvel);
    engine.model!.body_mass[bodyId] = origMass * massScale;
    for (let k = 0; k < 3; k++) engine.model!.body_inertia[bodyId * 3 + k] = origIn[k] * massScale;
    engine.mj.mj_setConst(engine.model!, engine.data!);
    engine.data!.qpos.set(sq); engine.data!.qvel.set(sv);
    for (let gi = 0; gi < engine.model!.ngeom * 3; gi++) engine.model!.geom_friction[gi] = origFric[gi] * fricScale;
    engine.forward();
  }
  core.reset();
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const obs = sc.getObservation(engine);
    let act;
    if (task === 'baseball') {
      const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsB, noise);
      act = decodeBaseballMotorReadout(obs, core.step(obsB, engine.dt), GAINS, spinEst, tB, { projY: enc.projY, projZ: enc.projZ });
    } else {
      const enc = encodeBinSortingObs(obs, obsB, noise);
      act = decodeBinSortingMotorReadout(obs, core.step(obsB, engine.dt), GAINS, tB, enc);
    }
    if (gainScale !== 1) {
      for (let i = 0; i < 6; i++) act.torques[i] = obs.qfrcBias[i] + (act.torques[i] - obs.qfrcBias[i]) * gainScale;
      for (let i = 0; i < 15; i++) act.handTorques[i] = obs.handQfrcBias[i] + (act.handTorques[i] - obs.handQfrcBias[i]) * gainScale;
    }
    sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
    if (sc.isDone(engine)) break;
  }
  const ev = sc.evaluateTrial(engine);
  const eTot = engine.metrics.mechanicalEnergyJ, eHand = engine.metrics.handEnergyJ, d = ev.discrepancy;
  let fitness = 0;
  if (task === 'baseball') {
    const parts = d.fingerPartsContacted ?? 0;
    fitness = -(28 * ((d.minPocketDistCm ?? 40) / 100) + 10 * ((d.taskErrorCm ?? 40) / 100) + 12 * ((d.endLocalDistCm ?? 40) / 100) + 22 * Math.max(0, (d.closureAtArrival ?? 0) - 0.28) + (d.ballDropped ? 8 : 0))
      - (0.08 * eTot + 0.16 * eHand + 0.008 * Math.max(0, (d.peakImpactForceN ?? 0) - 35))
      + 18 * Math.min(1, d.postContactClosure ?? 0) * (parts > 0 ? 1 : 0.35) + 18 * (d.pocketSeatedRatio ?? 0)
      + 2.8 * parts + (d.opposingContact ? 14 : 0) + 40 * (d.graspHoldSeconds ?? 0) + (d.wristRollSurvived ? 24 : 0) + (ev.success ? 42 : 0);
  } else {
    const picked = Boolean(d.blueBallPicked);
    fitness = -30 * ((d.minPocketDistCm ?? 35) / 100) - 28 * Math.max(0, (d.closureAtArrival ?? 0) - 0.28)
      + 14 * Math.min(1, d.postContactClosure ?? 0) * (picked ? 1 : 0.15) + 5.2 * (d.fingerPartsContacted ?? 0) + (picked ? 26 : 0)
      + 150 * Math.min(0.20, (d.maxBlueLiftCm ?? 0) / 100) + (d.blueBallLifted ? 32 : 0)
      - 115 * ((d.blueToTargetBinCm ?? 50) / 100) + (ev.success ? 125 : 0) - (d.redDistractorDisturbed ? 60 : 0) - (d.ballDropped ? 20 : 0)
      - 0.04 * eTot - 0.08 * eHand;
  }
  if (massScale !== 1 || fricScale !== 1) {
    engine.model!.body_mass[bodyId] = origMass;
    for (let k = 0; k < 3; k++) engine.model!.body_inertia[bodyId * 3 + k] = origIn[k];
    engine.mj.mj_setConst(engine.model!, engine.data!);
    engine.model!.geom_friction.set(origFric);
  }
  return { success: ev.success, fitness, energyJ: eTot };
}

async function main() {
  const task = (process.argv[2] ?? 'baseball') as TaskId;
  const s1Path = path.join(REV_DIR, `dna_${task}_final_stage1_val_selected.json`);
  const origPath = path.join(REV_DIR, `dna_${task}_final_val_selected.json`);
  if (!fs.existsSync(s1Path)) fs.copyFileSync(origPath, s1Path);
  const baseG: DigitalDnaGenome = JSON.parse(fs.readFileSync(s1Path, 'utf-8'));

  const engine = new MujocoEngine();
  await engine.init();
  const bSc = new BaseballCatchScenario(), binSc = new BinPickAndPlaceScenario();
  const valSeeds = task === 'baseball' ? VAL_T1 : VAL_T2;
  const testSeeds = task === 'baseball' ? TEST_T1 : TEST_T2;
  const trainBase = task === 'baseball' ? 18001 : 28001;

  const evalValJoint = (vec: Float64Array) => {
    const core = new DnaCore(unpack(baseG, vec, 0, 0));
    let nomOk = 0, modOk = 0, scoreSum = 0;
    for (const s of valSeeds) {
      const r1 = runEp(engine, task, bSc, binSc, core, s, 'nom');
      const r2 = runEp(engine, task, bSc, binSc, core, s, 'mod');
      if (r1.success) nomOk++;
      if (r2.success) modOk++;
      scoreSum += 0.5 * (r1.fitness + r2.fitness);
    }
    return { totalOk40: nomOk + modOk, nomOk20: nomOk, modOk20: modOk, score: scoreSum / valSeeds.length };
  };

  const t0 = performance.now();
  const rng = new FastRng(task === 'baseball' ? 77101 : 77202);
  const meanVec = pack(baseG);
  const D = meanVec.length, pairs = 6, POP = 12, maxGens = 35;
  const rawU = new Float64Array(POP);
  let uS = 0;
  for (let i = 0; i < POP; i++) { rawU[i] = Math.max(0, Math.log(POP / 2 + 1) - Math.log(i + 1)); uS += rawU[i]; }
  for (let i = 0; i < POP; i++) rawU[i] = rawU[i] / uS - 1 / POP;

  const initV = evalValJoint(meanVec);
  let bestValOk = initV.totalOk40, bestValScore = initV.score, bestGen = 0;
  let bestVec = Float64Array.from(meanVec);
  console.log(`[Stage-2 ${task} INIT] V_val40=${initV.totalOk40}/40 (Nom=${initV.nomOk20}/20, ModDR=${initV.modOk20}/20, score=${initV.score.toFixed(2)})`);

  let sigma = 0.075;
  const mA = new Float64Array(D), vA = new Float64Array(D);
  let totalRollouts = 40;

  for (let gen = 1; gen <= maxGens; gen++) {
    const off = (gen * 23) % 1600;
    const batch = [trainBase + off, trainBase + off + 1, trainBase + off + 2, trainBase + off + 3];
    const epsList: Float64Array[] = [];
    const cands: { idx: number; score: number; vec: Float64Array }[] = [];
    for (let p = 0; p < pairs; p++) {
      const eps = new Float64Array(D);
      for (let j = 0; j < D; j++) eps[j] = rng.gaussian();
      epsList.push(eps);
      for (const sign of [1, -1]) {
        const vc = new Float64Array(D);
        let l2 = 0;
        for (let j = 0; j < D; j++) { vc[j] = clamp(meanVec[j] + sign * sigma * eps[j], -10, 10); l2 += vc[j] * vc[j]; }
        const core = new DnaCore(unpack(baseG, vc, gen, 0));
        let sum = 0;
        for (let i = 0; i < batch.length; i++) {
          sum += runEp(engine, task, bSc, binSc, core, batch[i], i >= 2 ? 'mod' : 'nom').fitness;
          totalRollouts++;
        }
        cands.push({ idx: cands.length, score: sum / batch.length - 0.0025 * l2, vec: vc });
      }
    }
    cands.sort((a, b) => b.score - a.score);
    let sM = 0, sV = 0;
    for (let r = 0; r < POP; r++) sM += cands[r].score;
    sM /= POP;
    for (let r = 0; r < POP; r++) sV += (cands[r].score - sM) ** 2;
    const sStd = Math.sqrt(sV / POP) + 1e-6;
    const grad = new Float64Array(D);
    for (let r = 0; r < POP; r++) {
      const c = cands[r];
      const u = 0.55 * rawU[r] + 0.45 * ((c.score - sM) / sStd) / POP;
      const eps = epsList[Math.floor(c.idx / 2)];
      const sign = c.idx % 2 === 0 ? 1 : -1;
      for (let j = 0; j < D; j++) grad[j] += u * sign * eps[j];
    }
    for (let j = 0; j < D; j++) {
      mA[j] = 0.85 * mA[j] + 0.15 * grad[j];
      vA[j] = 0.99 * vA[j] + 0.01 * grad[j] * grad[j];
      meanVec[j] = clamp(meanVec[j] + (0.030 * (mA[j] / (1 - Math.pow(0.85, gen)))) / (Math.sqrt(vA[j] / (1 - Math.pow(0.99, gen))) + 1e-8), -10, 10);
    }
    if (gen % 5 === 0 || gen === maxGens) {
      for (const cand of [meanVec, cands[0].vec]) {
        const vv = evalValJoint(cand);
        totalRollouts += 40;
        if (vv.totalOk40 > bestValOk || (vv.totalOk40 === bestValOk && vv.score > bestValScore)) {
          bestValOk = vv.totalOk40; bestValScore = vv.score; bestGen = gen;
          bestVec = Float64Array.from(cand);
          console.log(`  [Stage-2 ${task} g=${gen}] NEW V_val40=${vv.totalOk40}/40 (Nom=${vv.nomOk20}/20, ModDR=${vv.modOk20}/20, score=${vv.score.toFixed(2)})`);
        }
      }
      for (let j = 0; j < D; j++) meanVec[j] = 0.88 * meanVec[j] + 0.12 * bestVec[j];
    }
    sigma = Math.max(0.025, sigma * 0.96);
  }

  const finalG = unpack(baseG, bestVec, bestGen, bestValScore);
  fs.writeFileSync(origPath, JSON.stringify(finalG, null, 2));

  // Single post-training evaluation on untouched fresh test set (n=100)
  const core = new DnaCore(finalG);
  let nomOk = 0, drOk = 0, nomE = 0, drE = 0;
  for (const s of testSeeds) {
    const r1 = runEp(engine, task, bSc, binSc, core, s, 'nom');
    const r2 = runEp(engine, task, bSc, binSc, core, s, 'sev');
    if (r1.success) nomOk++;
    if (r2.success) drOk++;
    nomE += r1.energyJ; drE += r2.energyJ;
  }
  const summary = {
    gitCommit: GIT_HASH,
    generatedAt: new Date().toISOString(),
    task,
    stage1Source: path.basename(s1Path),
    stage2Rollouts: totalRollouts,
    bestStage2Gen: bestGen,
    bestVal40: bestValOk,
    bestValScore: Number(bestValScore.toFixed(3)),
    testNomPct: nomOk, testNomCI: wilsonCI(nomOk, 100), testNomE: Number((nomE / 100).toFixed(2)),
    testDrPct: drOk, testDrCI: wilsonCI(drOk, 100), testDrE: Number((drE / 100).toFixed(2)),
    elapsedSec: Number(((performance.now() - t0) / 1000).toFixed(1))
  };
  fs.writeFileSync(path.join(REV_DIR, `stage2_refine_${task}_summary.json`), JSON.stringify(summary, null, 2));
  console.log(`[DONE Stage-2 ${task}] V_val40=${bestValOk}/40 | FRESH TEST(n=100) Nom=${nomOk}% (${summary.testNomE}J) DR=${drOk}% (${summary.testDrE}J) | ${summary.elapsedSec}s`);
  process.exit(0);
}

main().catch((e) => { console.error(e); process.exit(1); });
