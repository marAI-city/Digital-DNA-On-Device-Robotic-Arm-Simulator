/**
 * JCDE Digital DNA Benchmark Suite — Clean V_val-Selected Multi-Seed Clear-C Skill Gene Trainer
 *
 * Trains dedicated 728-active-param (912 B W8A32) `clear_red_to_bin_C` gene starting from
 * the new V_val-selected `benchmark_suite/dna_bin_sorting_final_val_selected.json` (with dyT sign flip),
 * selecting checkpoints strictly on disjoint V_val_clear (43001..43020).
 * Never touches fresh clutter test seeds (65001..65100)!
 */
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { buildScenarioMjcf } from '../src/physics/mjcfBuilder';
import { encodeBinSortingObs, decodeBinSortingMotorReadout, setPerceptionNoiseSeed } from '../src/models/digitalDnaAgent';
import { DEFAULT_DISTURBANCE } from '../src/scenarios/baseScenario';
import { SeededRNG } from '../src/utils/prng';
import type { AgentObservation, DigitalDnaGenome } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const REV_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'benchmark_suite');
const SHARD_DIR = path.join(REV_DIR, 'clear_c_shards');
fs.mkdirSync(SHARD_DIR, { recursive: true });

let GIT_HASH = 'unknown';
try { GIT_HASH = execSync('git rev-parse --short HEAD', { cwd: ROOT, encoding: 'utf-8' }).trim(); } catch {}

const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const isIn = (p: [number, number, number], c: [number, number, number], h: number) =>
  Math.abs(p[0] - c[0]) <= h && Math.abs(p[1] - c[1]) <= h && p[2] >= c[2] + 0.01 && p[2] <= c[2] + 0.14;

const VAL_CLEAR = Array.from({ length: 20 }, (_, i) => 43001 + i);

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

function pack(g: DigitalDnaGenome): Float64Array {
  const w = g.weights;
  return Float64Array.from([...w.W_phys, ...w.W_mem, ...w.b_soma, ...w.W_elig, ...w.W_out, ...w.b_out]);
}
function unpack(base: DigitalDnaGenome, vec: Float64Array, seed: number, fit: number): DigitalDnaGenome {
  const g: DigitalDnaGenome = JSON.parse(JSON.stringify(base));
  let off = 0;
  g.weights.W_phys = Array.from(vec.subarray(off, off + 288), (x) => Number(x.toFixed(5))); off += 288;
  g.weights.W_mem = Array.from(vec.subarray(off, off + 128), (x) => Number(x.toFixed(5))); off += 128;
  g.weights.b_soma = Array.from(vec.subarray(off, off + 16), (x) => Number(x.toFixed(5))); off += 16;
  g.weights.W_elig = Array.from(vec.subarray(off, off + 128), (x) => Number(x.toFixed(5))); off += 128;
  g.weights.W_out = Array.from(vec.subarray(off, off + 128), (x) => Number(x.toFixed(5))); off += 128;
  g.weights.b_out = Array.from(vec.subarray(off, off + 8), (x) => Number(x.toFixed(5)));
  g.genomeId = `dna-clear-red-binC-r1-s${seed}`;
  g.createdAt = new Date().toISOString();
  g.evolutionMeta = { generations: 32, seed, bestFitness: Number(fit.toFixed(4)), author: `Digital DNA Benchmark Suite (${GIT_HASH})` };
  return g;
}

function evalClearEpisode(engine: MujocoEngine, core: DnaCore, seed: number, lightDR = false) {
  const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: 4, includeAuxBinC: true });
  engine.loadXml(xml, 'r1_clear_k4.xml');
  engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0, 0]);
  engine.setHandQpos([-0.30, -0.44, -0.14, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06]);
  const blueAdr = engine.getJointQposAdr('blue_ball_free');
  const redAdrs = [1, 2, 3, 4].map((i) => engine.getJointQposAdr(`red_ball_${i}_free`));
  const redDofs = [1, 2, 3, 4].map((i) => engine.getJointDofAdr(`red_ball_${i}_free`));

  const rng = new SeededRNG(seed * 733 + 19);
  const ballZ = BIN_A[2] + 0.044;
  const pts: [number, number][] = [[BIN_A[0] + rng.range(-0.072, 0.072), BIN_A[1] + rng.range(-0.072, 0.072)]];
  for (let i = 0; i < 4; i++) {
    let pl: [number, number] | null = null;
    for (let a = 0; a < 200; a++) {
      const rx = BIN_A[0] + rng.range(-0.10, 0.10), ry = BIN_A[1] + rng.range(-0.10, 0.10);
      if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= 0.088)) { pl = [rx, ry]; break; }
    }
    pts.push(pl ?? [BIN_A[0] + rng.range(-0.10, 0.10), BIN_A[1] + rng.range(-0.10, 0.10)]);
  }
  const d = engine.data!;
  const setB = (a: number, x: number, y: number) => {
    d.qpos[a] = x; d.qpos[a + 1] = y; d.qpos[a + 2] = ballZ;
    d.qpos[a + 3] = 1; d.qpos[a + 4] = 0; d.qpos[a + 5] = 0; d.qpos[a + 6] = 0;
  };
  setB(blueAdr, pts[0][0], pts[0][1]);
  for (let i = 0; i < 4; i++) setB(redAdrs[i], pts[i + 1][0], pts[i + 1][1]);
  engine.forward(); engine.resetMetrics();

  let targetIdx = 0, bestDist = Infinity;
  for (let i = 0; i < 4; i++) {
    const dist = Math.hypot(pts[i + 1][0] - pts[0][0], pts[i + 1][1] - pts[0][1]);
    if (dist < bestDist) { bestDist = dist; targetIdx = i; }
  }
  const tAdr = redAdrs[targetIdx], tDof = redDofs[targetIdx];
  const others = [blueAdr, ...redAdrs.filter((_, i) => i !== targetIdx)];

  engine.includeRedTactile = true;
  engine.targetTactileGeomId = engine.getGeomId(`red_ball_${targetIdx + 1}_geom`);
  setPerceptionNoiseSeed(seed * 31 + 7);
  const noise = lightDR ? { posStdM: 0.006, velStdMs: 0.06 } : undefined;
  core.reset();
  const obsB = new Float32Array(18), tB = new Float64Array(6);

  let minD = Infinity, maxZ = ballZ, contacted = false, mask = 0;
  let preSum = 0, preCnt = 0, postSum = 0, postCnt = 0, overCSum = 0, overCCnt = 0;
  for (let s = 0; s < 1050; s++) {
    const { q, qd, qfrcBias } = engine.getArmState(), { handQ, handQd, handQfrcBias } = engine.getHandState();
    const eePos = engine.getEndEffectorPos(), eeMat = engine.getEndEffectorMat(), { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
    const hc = engine.metrics.handContact;
    let near: [number, number, number] = [0.5, -0.16, 0.284], bd = Infinity;
    for (const a of others) {
      const dd = Math.hypot(d.qpos[a] - eePos[0], d.qpos[a + 1] - eePos[1], d.qpos[a + 2] - eePos[2]);
      if (dd < bd) { bd = dd; near = [d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]]; }
    }
    const obs: AgentObservation = {
      scenario: 'bin_sorting', simTime: engine.metrics.simTime, dt: engine.dt,
      q, qd, qfrcBias, handQ, handQd, handQfrcBias, eePos, eeVel, eeMat, jacP, jacR,
      objectPos: [d.qpos[tAdr], d.qpos[tAdr + 1], d.qpos[tAdr + 2]],
      objectVel: [d.qvel[tDof], d.qvel[tDof + 1], d.qvel[tDof + 2]],
      targetPos: [BIN_C[0], BIN_C[1], BIN_C[2] + 0.12],
      sloshAngles: [0, 0], sloshAngVels: [0, 0], impactForceN: hc.totalHandForceN, phase: 0,
      extra: { redX: near[0], redY: near[1], redZ: near[2], handContactN: hc.totalHandForceN, fingerPartsTouching: hc.activePartsCount }
    };
    const enc = encodeBinSortingObs(obs, obsB, noise);
    const act = decodeBinSortingMotorReadout(obs, core.step(obsB, engine.dt), GAINS, tB, enc);
    const cNow = act.handGraspClosure ?? 0;
    const dObj = Math.hypot(obs.objectPos[0] - eePos[0], obs.objectPos[1] - eePos[1], obs.objectPos[2] - (eePos[2] - 0.042));
    const dOverC = Math.hypot(obs.objectPos[0] - BIN_C[0], obs.objectPos[1] - BIN_C[1]);
    if (dObj < minD) minD = dObj;
    if (!contacted && dObj > 0.055) { preSum += cNow; preCnt++; }
    else if (contacted && dOverC < 0.145 && maxZ >= BIN_A[2] + 0.12) { overCSum += cNow; overCCnt++; }
    else if (contacted) { postSum += cNow; postCnt++; }
    engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
    if (d.qpos[tAdr + 2] > maxZ) maxZ = d.qpos[tAdr + 2];
    if (hc.totalHandForceN > 0.2 && hc.activePartsCount >= 2) { contacted = true; mask |= hc.activePartsMask; }
  }
  engine.includeRedTactile = false; engine.targetTactileGeomId = -1;

  let parts = 0; for (let b = 0; b < 6; b++) if (mask & (1 << b)) parts++;
  const tp: [number, number, number] = [d.qpos[tAdr], d.qpos[tAdr + 1], d.qpos[tAdr + 2]];
  const bp: [number, number, number] = [d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]];
  const inC = isIn(tp, BIN_C, 0.135);
  const blueSafe = isIn(bp, BIN_A, 0.145);
  const dC = Math.hypot(tp[0] - BIN_C[0], tp[1] - BIN_C[1]);
  const lifted = contacted && maxZ >= BIN_A[2] + 0.125;
  const success = contacted && parts >= 3 && lifted && inC && blueSafe;
  const preC = preCnt > 0 ? preSum / preCnt : 0;
  const postC = postCnt > 0 ? postSum / postCnt : 0;
  const overCOpen = overCCnt > 0 ? Math.max(0, 1.0 - overCSum / overCCnt) : 0;
  const holdPenalty = lifted ? 130 * Math.max(0, tp[2] - 0.33) : 0;
  const fitness =
    -30 * minD - 28 * Math.max(0, preC - 0.28) + 14 * Math.min(1, postC) * (contacted ? 1 : 0.15)
    + 5.2 * parts + (contacted && parts >= 3 ? 26 : 0) + 140 * Math.min(0.20, Math.max(0, maxZ - ballZ))
    + (lifted ? 32 : 0) - 125 * dC + 65 * overCOpen - holdPenalty + (inC ? 155 : 0) - (blueSafe ? 0 : 60)
    - (tp[2] < 0.12 ? 25 : 0) - 0.04 * engine.metrics.mechanicalEnergyJ;
  return { success, fitness };
}

async function main() {
  const args = process.argv.slice(2);
  const aggregateOnly = args.includes('--aggregate');
  const seedIdx = args.indexOf('--seed');
  const trainSeed = seedIdx >= 0 ? Number(args[seedIdx + 1]) : 101;

  if (aggregateOnly) {
    const files = fs.readdirSync(SHARD_DIR).filter((f) => f.endsWith('.json')).sort();
    const runs = files.map((f) => JSON.parse(fs.readFileSync(path.join(SHARD_DIR, f), 'utf-8')));
    runs.sort((a, b) => (b.valOk20 - a.valOk20) || (b.valScore - a.valScore));
    const winner = runs[0];
    fs.writeFileSync(path.join(REV_DIR, 'dna_clear_red_binC_final_val_selected.json'), JSON.stringify(winner.genome, null, 2));
    fs.writeFileSync(path.join(REV_DIR, 'clear_c_3seed_summary.json'), JSON.stringify({
      gitCommit: GIT_HASH,
      generatedAt: new Date().toISOString(),
      valSeeds: VAL_CLEAR,
      winnerSeed: winner.seed,
      runs: runs.map(({ genome, ...rest }) => rest)
    }, null, 2));
    console.log(`[AGGREGATED Clear-C R1] Winner=s${winner.seed} (${winner.valOk20}/20 = ${winner.valPct}%, score=${winner.valScore})`);
    process.exit(0);
  }

  const basePath = path.join(REV_DIR, 'dna_bin_sorting_final_val_selected.json');
  const baseG: DigitalDnaGenome = JSON.parse(fs.readFileSync(basePath, 'utf-8'));
  // Invert lateral dyT input weight sign so warm-start naturally heads toward -Y Auxiliary Bin C!
  const warmG: DigitalDnaGenome = JSON.parse(JSON.stringify(baseG));
  for (let i = 0; i < 16; i++) warmG.weights.W_phys[i * 18 + 4] *= -1.0;

  const engine = new MujocoEngine();
  await engine.init();

  const t0 = performance.now();
  const rng = new FastRng(trainSeed * 9137 + 41);
  const meanVec = pack(warmG);
  const D = meanVec.length, pairs = 8, POP = 16, maxGens = 32;
  const rawU = new Float64Array(POP);
  let uS = 0;
  for (let i = 0; i < POP; i++) { rawU[i] = Math.max(0, Math.log(POP / 2 + 1) - Math.log(i + 1)); uS += rawU[i]; }
  for (let i = 0; i < POP; i++) rawU[i] = rawU[i] / uS - 1 / POP;

  let sigma = 0.14, bestValOk = -1, bestValScore = -1e9;
  let bestVec = Float64Array.from(meanVec);
  const mA = new Float64Array(D), vA = new Float64Array(D);

  const evalBatch = (vec: Float64Array, seeds: number[], dr: boolean, regW: number) => {
    let sum = 0, ok = 0, l2 = 0;
    if (regW > 0) for (let i = 0; i < D; i++) l2 += vec[i] * vec[i];
    const core = new DnaCore(unpack(baseG, vec, trainSeed, 0));
    for (let i = 0; i < seeds.length; i++) {
      const r = evalClearEpisode(engine, core, seeds[i], dr && i === seeds.length - 1);
      if (r.success) ok++;
      sum += r.fitness;
    }
    return { ok, score: sum / seeds.length - regW * l2 };
  };

  for (let gen = 1; gen <= maxGens; gen++) {
    const b0 = 28201 + ((gen * 13 + trainSeed * 19) % 700);
    const batch = [b0, b0 + 1, b0 + 2, b0 + 3];
    const epsList: Float64Array[] = [];
    const cands: { idx: number; score: number; vec: Float64Array }[] = [];
    for (let p = 0; p < pairs; p++) {
      const eps = new Float64Array(D);
      for (let j = 0; j < D; j++) eps[j] = rng.gaussian();
      epsList.push(eps);
      for (const sign of [1, -1]) {
        const vc = new Float64Array(D);
        for (let j = 0; j < D; j++) vc[j] = clamp(meanVec[j] + sign * sigma * eps[j], -10, 10);
        const ev = evalBatch(vc, batch, gen >= 12, 0.002);
        cands.push({ idx: cands.length, score: ev.score, vec: vc });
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
    const lr = 0.055 * Math.pow(0.96, gen);
    for (let j = 0; j < D; j++) {
      mA[j] = 0.85 * mA[j] + 0.15 * grad[j];
      vA[j] = 0.99 * vA[j] + 0.01 * grad[j] * grad[j];
      meanVec[j] = clamp(meanVec[j] + (lr * (mA[j] / (1 - Math.pow(0.85, gen)))) / (Math.sqrt(vA[j] / (1 - Math.pow(0.99, gen))) + 1e-8), -10, 10);
    }
    if (gen % 4 === 0 || gen === maxGens) {
      for (const cand of [meanVec, cands[0].vec]) {
        const vv = evalBatch(cand, VAL_CLEAR, false, 0);
        if (vv.ok > bestValOk || (vv.ok === bestValOk && vv.score > bestValScore)) {
          bestValOk = vv.ok; bestValScore = vv.score; bestVec = Float64Array.from(cand);
        }
      }
      for (let j = 0; j < D; j++) meanVec[j] = 0.88 * meanVec[j] + 0.12 * bestVec[j];
      console.log(`  [Clear-C s${trainSeed} g=${gen}] best V_val=${bestValOk}/20 (${bestValOk * 5}%, score=${bestValScore.toFixed(1)})`);
    }
    sigma = Math.max(0.035, sigma * 0.96);
  }

  const genome = unpack(baseG, bestVec, trainSeed, bestValScore);
  const run = { seed: trainSeed, valOk20: bestValOk, valPct: bestValOk * 5, valScore: Number(bestValScore.toFixed(2)), elapsedSec: Number(((performance.now() - t0) / 1000).toFixed(1)), genome };
  fs.writeFileSync(path.join(SHARD_DIR, `clear_c_s${trainSeed}.json`), JSON.stringify(run, null, 2));
  console.log(`[DONE Clear-C R1 s${trainSeed}] V_val=${run.valOk20}/20 (${run.valPct}%) score=${run.valScore} (${run.elapsedSec}s)`);
  process.exit(0);
}

main().catch((e) => { console.error(e); process.exit(1); });
