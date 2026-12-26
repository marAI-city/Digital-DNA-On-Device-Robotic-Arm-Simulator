/**
 * Matched Stage-2 Closed-Loop DR Refinement Trainer (6 Compact Architectures x 5 Stage-1 Seeds x 2 Tasks = 60 Runs)
 *
 * Strictly follows presets/training_checkpoints/matched_stage2/PROTOCOL.md:
 *   - Operates across all 6 compact architectures: linear_152, compact_mlp, full_dna, single_tau, no_l2, ctrnn
 *   - Loads frozen Stage-1 checkpoints from presets/training_checkpoints/benchmark_suite/p0_shards/ (never overwrites!)
 *   - Identical 2,280-rollout Stage-2 DR refinement protocol across all architectures (regW = 0 ONLY for no_l2)
 *   - Checkpoint selection uses ONLY V_val (20 validation seeds x 2 regimes = 40 episodes)
 *   - ZERO test seeds loaded or evaluated in this script (strictly separated into matched_stage2_eval.ts)
 *   - Saves all frozen checkpoints (including failed seeds), validation history, and git commit to
 *     presets/training_checkpoints/matched_stage2/checkpoints/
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
import type { DigitalDnaGenome } from '../src/types';

export type TaskId = 'baseball' | 'bin_sorting';
export type CompactArchId = 'linear_152' | 'compact_mlp' | 'full_dna' | 'single_tau' | 'no_l2' | 'ctrnn';

const ROOT = path.resolve(process.cwd(), '..');
const BENCH_SHARDS = path.join(ROOT, 'presets', 'training_checkpoints', 'benchmark_suite', 'p0_shards');
const OUT_ROOT = path.join(ROOT, 'presets', 'training_checkpoints', 'matched_stage2');
const CKPT_DIR = path.join(OUT_ROOT, 'checkpoints');
fs.mkdirSync(CKPT_DIR, { recursive: true });

const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

let GIT_HASH = 'unknown';
try { GIT_HASH = execSync('git rev-parse --short HEAD', { cwd: ROOT, encoding: 'utf-8' }).trim(); } catch {}

// ============================================================================
// Runtime Seed Partition Disjointness Assertion (NO test seeds used during training!)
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

function assertDisjointSeedPartitions(): void {
  const expand = (r: readonly [number, number]) => Array.from({ length: r[1] - r[0] + 1 }, (_, i) => r[0] + i);
  const buckets: [string, number[]][] = [
    ['trainT1', expand(SEED_PARTITIONS.trainT1Range)],
    ['trainT2', expand(SEED_PARTITIONS.trainT2Range)],
    ['valT1', SEED_PARTITIONS.valT1],
    ['valT2', SEED_PARTITIONS.valT2],
    ['demoT1', expand(SEED_PARTITIONS.demoT1Range)],
    ['demoT2', expand(SEED_PARTITIONS.demoT2Range)],
    ['demoClear', expand(SEED_PARTITIONS.demoClearRange)],
    ['test100T1', SEED_PARTITIONS.test100T1],
    ['test100T2', SEED_PARTITIONS.test100T2],
    ['freshTest500T1', SEED_PARTITIONS.freshTest500T1],
    ['freshTest500T2', SEED_PARTITIONS.freshTest500T2],
    ['stressT1', expand(SEED_PARTITIONS.stressT1Range)],
    ['clutterT2', expand(SEED_PARTITIONS.clutterT2Range)],
  ];
  const seen = new Map<number, string>();
  for (const [name, list] of buckets) {
    for (const s of list) {
      const prev = seen.get(s);
      if (prev && prev !== name) throw new Error(`SEED PARTITION VIOLATION: ${s} in ${prev} and ${name}`);
      seen.set(s, name);
    }
  }
}
assertDisjointSeedPartitions();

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

interface Core {
  reset(): void;
  step(obs: Float32Array, dt: number): Float32Array;
}

function packDna(g: DigitalDnaGenome): Float64Array {
  const w = g.weights;
  return Float64Array.from([...w.W_phys, ...w.W_mem, ...w.b_soma, ...w.W_elig, ...w.W_out, ...w.b_out]);
}

function unpackDna(base: DigitalDnaGenome, vec: Float64Array, gen: number, fit: number): DigitalDnaGenome {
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
  g.evolutionMeta = { generations: 45 + gen, seed: base.evolutionMeta.seed, bestFitness: Number(fit.toFixed(4)), author: `Matched Stage-2 (${GIT_HASH})` };
  return g;
}

class DnaCore implements Core {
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

class CtrnnCore implements Core {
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

class CompactMlpCore implements Core {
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

class Linear152Core implements Core {
  out = new Float32Array(8);
  constructor(private w: Float64Array) {}
  reset() {}
  step(obs: Float32Array): Float32Array {
    for (let o = 0; o < 8; o++) {
      let s = this.w[144 + o];
      for (let j = 0; j < 18; j++) s += this.w[o * 18 + j] * obs[j];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

function round5(vec: Float64Array): Float64Array {
  const out = new Float64Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = Number(vec[i].toFixed(5));
  return out;
}

function makeCore(arch: CompactArchId, baseG: DigitalDnaGenome | null, vec: Float64Array, gen = 0): Core {
  if (arch === 'full_dna' || arch === 'single_tau' || arch === 'no_l2') {
    return new DnaCore(unpackDna(baseG!, vec, gen, 0));
  }
  const rv = round5(vec);
  if (arch === 'ctrnn') return new CtrnnCore(rv, 0.010);
  if (arch === 'compact_mlp') return new CompactMlpCore(rv);
  return new Linear152Core(rv);
}

function runEp(
  engine: MujocoEngine, task: TaskId, bSc: BaseballCatchScenario, binSc: BinPickAndPlaceScenario,
  core: Core, seed: number, drLevel: 'nom' | 'mod' | 'sev'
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
  const args = process.argv.slice(2);
  const getArg = (k: string, def: string) => {
    const idx = args.indexOf(k);
    return idx >= 0 && args[idx + 1] ? args[idx + 1] : def;
  };
  const task = getArg('--task', 'baseball') as TaskId;
  const arch = getArg('--arch', 'full_dna') as CompactArchId;
  const trainSeed = Number(getArg('--seed', '101'));
  const force = args.includes('--force');

  const outPath = path.join(CKPT_DIR, `s2_${task}_${arch}_s${trainSeed}.json`);
  if (!force && fs.existsSync(outPath)) {
    const prev = JSON.parse(fs.readFileSync(outPath, 'utf-8'));
    console.log(`[SKIP EXISTING] ${path.basename(outPath)} | V_val40=${prev.bestVal40}/40 (${prev.bestValScore})`);
    return;
  }

  const s1Path = path.join(BENCH_SHARDS, `shard_${task}_${arch}_s${trainSeed}.json`);
  if (!fs.existsSync(s1Path)) throw new Error(`Missing Stage-1 shard: ${s1Path}`);
  const s1 = JSON.parse(fs.readFileSync(s1Path, 'utf-8'));
  const isDnaLike = arch === 'full_dna' || arch === 'single_tau' || arch === 'no_l2';
  const baseG: DigitalDnaGenome | null = isDnaLike ? (s1.genome as DigitalDnaGenome) : null;
  const meanVec: Float64Array = isDnaLike ? packDna(baseG!) : Float64Array.from(s1.rawVec as number[]);
  const D = meanVec.length;

  const engine = new MujocoEngine();
  await engine.init();
  const bSc = new BaseballCatchScenario(), binSc = new BinPickAndPlaceScenario();
  const valSeeds = task === 'baseball' ? SEED_PARTITIONS.valT1 : SEED_PARTITIONS.valT2;
  const trainBase = task === 'baseball' ? 18001 : 28001;

  const evalValJoint = (vec: Float64Array) => {
    const core = makeCore(arch, baseG, vec, 0);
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
  // Exact RNG seed alignment: 77000 + 101 = 77101 (baseball s101), 77000 + 202 = 77202 (bin_sorting s202)
  const rngSeed = 77000 + trainSeed;
  const rng = new FastRng(rngSeed);
  const pairs = 6, POP = 12, maxGens = 35;
  const regW = arch === 'no_l2' ? 0.0 : 0.0025;
  const rawU = new Float64Array(POP);
  let uS = 0;
  for (let i = 0; i < POP; i++) { rawU[i] = Math.max(0, Math.log(POP / 2 + 1) - Math.log(i + 1)); uS += rawU[i]; }
  for (let i = 0; i < POP; i++) rawU[i] = rawU[i] / uS - 1 / POP;

  const initV = evalValJoint(meanVec);
  let bestValOk = initV.totalOk40, bestValNom20 = initV.nomOk20, bestValMod20 = initV.modOk20;
  let bestValScore = initV.score, bestGen = 0;
  let bestVec = Float64Array.from(meanVec);
  const valHistory: { gen: number; val40: number; nom20: number; mod20: number; score: number }[] = [
    { gen: 0, val40: initV.totalOk40, nom20: initV.nomOk20, mod20: initV.modOk20, score: Number(initV.score.toFixed(3)) }
  ];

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
        const core = makeCore(arch, baseG, vc, gen);
        let sum = 0;
        for (let i = 0; i < batch.length; i++) {
          sum += runEp(engine, task, bSc, binSc, core, batch[i], i >= 2 ? 'mod' : 'nom').fitness;
          totalRollouts++;
        }
        cands.push({ idx: cands.length, score: sum / batch.length - regW * l2, vec: vc });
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
          bestValOk = vv.totalOk40; bestValNom20 = vv.nomOk20; bestValMod20 = vv.modOk20;
          bestValScore = vv.score; bestGen = gen;
          bestVec = Float64Array.from(cand);
        }
      }
      valHistory.push({ gen, val40: bestValOk, nom20: bestValNom20, mod20: bestValMod20, score: Number(bestValScore.toFixed(3)) });
      for (let j = 0; j < D; j++) meanVec[j] = 0.88 * meanVec[j] + 0.12 * bestVec[j];
    }
    sigma = Math.max(0.025, sigma * 0.96);
  }

  const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(1));
  const payload = {
    gitCommit: GIT_HASH,
    generatedAt: new Date().toISOString(),
    task,
    arch,
    trainSeed,
    paramDim: D,
    stage1Source: path.basename(s1Path),
    stage2Config: {
      pairs, POP, maxGens, batchSize: 4, drRatio: 0.5, sigma0: 0.075, sigmaDecay: 0.96, sigmaMin: 0.025,
      lr: 0.030, beta1: 0.85, beta2: 0.99, regW, wClamp: 10.0, rngSeed, totalRollouts
    },
    initVal40: initV.totalOk40,
    initValNom20: initV.nomOk20,
    initValMod20: initV.modOk20,
    initValScore: Number(initV.score.toFixed(3)),
    bestStage2Gen: bestGen,
    bestVal40: bestValOk,
    bestValNom20: bestValNom20,
    bestValMod20: bestValMod20,
    bestValScore: Number(bestValScore.toFixed(3)),
    valHistory,
    genome: isDnaLike ? unpackDna(baseG!, bestVec, bestGen, bestValScore) : null,
    rawVec: isDnaLike ? undefined : Array.from(bestVec, (x) => Number(x.toFixed(5))),
    elapsedSec
  };
  fs.writeFileSync(outPath, JSON.stringify(payload, null, 2));
  console.log(
    `[S2 DONE ${task}/${arch}/s${trainSeed}] init=${initV.totalOk40}/40 -> best=${bestValOk}/40 ` +
    `(Nom=${bestValNom20}/20 ModDR=${bestValMod20}/20 score=${payload.bestValScore} g=${bestGen}) | ` +
    `rollouts=${totalRollouts} | ${elapsedSec}s`
  );
  process.exit(0);
}

main().catch((e) => { console.error(e); process.exit(1); });
