/**
 * JCDE Digital DNA Benchmark Suite — Disjoint Teacher Demo & Multi-Tier / Clutter DAgger Collector
 *
 * Uses the new V_val-selected Digital DNA Benchmark Suite Digital DNA teachers:
 *   - benchmark_suite/dna_baseball_final_val_selected.json      -> seeds 31001..31750 (400 nominal + 350 multi-tier/DR)
 *   - benchmark_suite/dna_bin_sorting_final_val_selected.json   -> seeds 32001..32450 (450 sorting trajectories incl. noise/DR)
 *   - benchmark_suite/dna_clear_red_binC_final_val_selected.json -> seeds 33001..33400 (400 K=4/6/8 Bin-C clearing trajectories)
 *
 * ZERO overlap with Train (16001..29999), V_val (41001..43020), or Fresh Test (50001..65100)!
 */
import fs from 'node:fs';
import path from 'node:path';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { BaseballCatchScenario } from '../src/scenarios/baseballCatch';
import { BinPickAndPlaceScenario } from '../src/scenarios/binPickAndPlace';
import { buildScenarioMjcf } from '../src/physics/mjcfBuilder';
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
const DEMO_DIR = path.join(REV_DIR, 'heavy_demos');
fs.mkdirSync(DEMO_DIR, { recursive: true });
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];
const isIn = (p: [number, number, number], c: [number, number, number], h: number) =>
  Math.abs(p[0] - c[0]) <= h && Math.abs(p[1] - c[1]) <= h && p[2] >= c[2] + 0.01 && p[2] <= c[2] + 0.14;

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

function saveDemos(name: string, obsChunks: Float32Array[], actChunks: Float32Array[], lens: number[]) {
  const totalSteps = lens.reduce((a, b) => a + b, 0);
  const obsAll = new Float32Array(totalSteps * 18);
  const actAll = new Float32Array(totalSteps * 8);
  let off = 0;
  for (let i = 0; i < lens.length; i++) {
    obsAll.set(obsChunks[i], off * 18);
    actAll.set(actChunks[i], off * 8);
    off += lens[i];
  }
  fs.writeFileSync(path.join(DEMO_DIR, `${name}_obs.f32`), Buffer.from(obsAll.buffer));
  fs.writeFileSync(path.join(DEMO_DIR, `${name}_act.f32`), Buffer.from(actAll.buffer));
  fs.writeFileSync(path.join(DEMO_DIR, `${name}_lens.i32`), Buffer.from(Int32Array.from(lens).buffer));
  console.log(`[SAVED ${name}] ${lens.length} episodes, ${totalSteps} steps`);
}

async function main() {
  const engine = new MujocoEngine();
  await engine.init();
  const bSc = new BaseballCatchScenario();
  const binSc = new BinPickAndPlaceScenario();

  const dnaT1: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(REV_DIR, 'dna_baseball_final_val_selected.json'), 'utf-8'));
  const dnaT2: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(REV_DIR, 'dna_bin_sorting_final_val_selected.json'), 'utf-8'));
  const dnaClr: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(REV_DIR, 'dna_clear_red_binC_final_val_selected.json'), 'utf-8'));

  // 1. Task 1 Baseball (seeds 31001..31750: 400 nominal/DR + 350 multi-tier speeds/noise)
  {
    const core = new DnaCore(dnaT1);
    const obsChunks: Float32Array[] = [], actChunks: Float32Array[] = [], lens: number[] = [];
    const obsBuf = new Float32Array(18), tBuf = new Float64Array(6);
    for (let i = 0; i < 750; i++) {
      const seed = 31001 + i;
      const rng = new SeededRNG(seed * 193 + 11);
      const isStress = i >= 400;
      const tier = isStress ? (i % 5) : 0;
      const spinMax = isStress ? [1.1, 1.8, 2.4, 3.0, 3.5][tier] : 1.1;
      const spin = Number(rng.range(-spinMax, spinMax).toFixed(3));
      const usePrior = seed % 10 !== 1 && seed % 10 !== 6;
      const spinEst = usePrior ? spin * 0.95 : 0;
      setPerceptionNoiseSeed(seed * 31 + 7);
      bSc.reset(engine, seed, { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 }, usePrior ? 2 : 1);
      if (isStress) {
        const vxR: [number, number][] = [[1.66, 2.30], [2.30, 3.00], [3.00, 3.60], [3.60, 4.20], [4.20, 4.80]];
        const bQ = engine.getJointQposAdr('baseball_free'), bD = engine.getJointDofAdr('baseball_free');
        const vx = -rng.range(vxR[tier][0], vxR[tier][1]);
        const lx = engine.data!.qpos[bQ], ly = engine.data!.qpos[bQ + 1], lz = engine.data!.qpos[bQ + 2];
        const tN = (0.58 - lx) / vx;
        const tY = rng.range(-0.29, 0.29), tZ = 0.72 + rng.range(-0.15, 0.15);
        engine.data!.qvel[bD] = vx;
        engine.data!.qvel[bD + 1] = (tY - ly - 0.5 * spin * tN * tN) / tN;
        engine.data!.qvel[bD + 2] = (tZ - lz + 0.5 * 9.81 * tN * tN) / tN;
        engine.forward();
      }
      const noiseMm = isStress ? [0, 8, 12, 18, 25][tier] : (i % 3 === 0 ? 12 : 0);
      const noise: PerceptionNoiseConfig | undefined = noiseMm > 0 ? { posStdM: noiseMm / 1000, velStdMs: noiseMm / 100 } : undefined;
      core.reset();
      const maxSteps = Math.ceil(bSc.maxDurationS / engine.dt) + 2;
      const epO: number[] = [], epA: number[] = [];
      for (let s = 0; s < maxSteps; s++) {
        const obs = bSc.getObservation(engine);
        const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf, noise);
        const o = core.step(obsBuf, engine.dt);
        for (let k = 0; k < 18; k++) epO.push(obsBuf[k]);
        for (let k = 0; k < 8; k++) epA.push(o[k]);
        const act = decodeBaseballMotorReadout(obs, o, GAINS, spinEst, tBuf, { projY: enc.projY, projZ: enc.projZ });
        bSc.beforeStep(engine, act); engine.step(); bSc.afterStep(engine, act);
        if (bSc.isDone(engine)) break;
      }
      const ev = bSc.evaluateTrial(engine);
      if (ev.success) {
        obsChunks.push(Float32Array.from(epO));
        actChunks.push(Float32Array.from(epA));
        lens.push(epA.length / 8);
      }
    }
    saveDemos('baseball', obsChunks, actChunks, lens);
  }

  // 2. Task 2 Bin Sorting (seeds 32001..32550 -> keep ~400+ successful trajectories incl. vision noise)
  {
    const core = new DnaCore(dnaT2);
    const obsChunks: Float32Array[] = [], actChunks: Float32Array[] = [], lens: number[] = [];
    const obsBuf = new Float32Array(18), tBuf = new Float64Array(6);
    for (let i = 0; i < 550; i++) {
      const seed = 32001 + i;
      setPerceptionNoiseSeed(seed * 31 + 7);
      binSc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' });
      binSc.reset(engine, seed, { ...DEFAULT_DISTURBANCE }, 1);
      const noise: PerceptionNoiseConfig | undefined = i % 3 === 0 ? { posStdM: 0.012, velStdMs: 0.12 } : undefined;
      core.reset();
      const maxSteps = Math.ceil(binSc.maxDurationS / engine.dt) + 2;
      const epO: number[] = [], epA: number[] = [];
      for (let s = 0; s < maxSteps; s++) {
        const obs = binSc.getObservation(engine);
        const enc = encodeBinSortingObs(obs, obsBuf, noise);
        const o = core.step(obsBuf, engine.dt);
        for (let k = 0; k < 18; k++) epO.push(obsBuf[k]);
        for (let k = 0; k < 8; k++) epA.push(o[k]);
        const act = decodeBinSortingMotorReadout(obs, o, GAINS, tBuf, enc);
        binSc.beforeStep(engine, act); engine.step(); binSc.afterStep(engine, act);
        if (binSc.isDone(engine)) break;
      }
      const ev = binSc.evaluateTrial(engine);
      if (ev.success) {
        obsChunks.push(Float32Array.from(epO));
        actChunks.push(Float32Array.from(epA));
        lens.push(epA.length / 8);
      }
    }
    saveDemos('bin_sorting', obsChunks, actChunks, lens);
  }

  // 3. Clear-C Red -> Bin C Clearing (seeds 33001..33500 across K in {4, 6, 8})
  {
    const core = new DnaCore(dnaClr);
    const obsChunks: Float32Array[] = [], actChunks: Float32Array[] = [], lens: number[] = [];
    const obsBuf = new Float32Array(18), tBuf = new Float64Array(6);
    const KS = [4, 6, 8];
    for (let i = 0; i < 480; i++) {
      const seed = 33001 + i;
      const K = KS[i % 3];
      const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: K, includeAuxBinC: true });
      engine.loadXml(xml, `r1_demo_clr_k${K}.xml`);
      engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0, 0]);
      engine.setHandQpos([-0.30, -0.44, -0.14, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06]);
      const blueAdr = engine.getJointQposAdr('blue_ball_free');
      const redAdrs = Array.from({ length: K }, (_, j) => engine.getJointQposAdr(`red_ball_${j + 1}_free`));
      const redDofs = Array.from({ length: K }, (_, j) => engine.getJointDofAdr(`red_ball_${j + 1}_free`));
      const rng = new SeededRNG(seed * 733 + K * 97 + 19);
      const minSep = K <= 4 ? 0.088 : K <= 6 ? 0.080 : 0.077;
      const pts: [number, number][] = [[BIN_A[0] + rng.range(-0.072, 0.072), BIN_A[1] + rng.range(-0.072, 0.072)]];
      for (let j = 0; j < K; j++) {
        let pl: [number, number] | null = null;
        for (let a = 0; a < 250; a++) {
          const rx = BIN_A[0] + rng.range(-0.104, 0.104), ry = BIN_A[1] + rng.range(-0.104, 0.104);
          if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= minSep)) { pl = [rx, ry]; break; }
        }
        pts.push(pl ?? [BIN_A[0] + rng.range(-0.10, 0.10), BIN_A[1] + rng.range(-0.10, 0.10)]);
      }
      const d = engine.data!;
      const setB = (a: number, x: number, y: number) => {
        d.qpos[a] = x; d.qpos[a + 1] = y; d.qpos[a + 2] = BIN_A[2] + 0.044;
        d.qpos[a + 3] = 1; d.qpos[a + 4] = 0; d.qpos[a + 5] = 0; d.qpos[a + 6] = 0;
      };
      setB(blueAdr, pts[0][0], pts[0][1]);
      for (let j = 0; j < K; j++) setB(redAdrs[j], pts[j + 1][0], pts[j + 1][1]);
      engine.forward(); engine.resetMetrics();

      let targetIdx = 0, bd0 = Infinity;
      for (let j = 0; j < K; j++) {
        const dd = Math.hypot(pts[j + 1][0] - pts[0][0], pts[j + 1][1] - pts[0][1]);
        if (dd < bd0) { bd0 = dd; targetIdx = j; }
      }
      const tAdr = redAdrs[targetIdx], tDof = redDofs[targetIdx];
      const others = [blueAdr, ...redAdrs.filter((_, j) => j !== targetIdx)];
      engine.includeRedTactile = true;
      engine.targetTactileGeomId = engine.getGeomId(`red_ball_${targetIdx + 1}_geom`);
      setPerceptionNoiseSeed(seed * 31 + 7);
      const noise = i % 3 === 0 ? { posStdM: 0.010, velStdMs: 0.10 } : undefined;
      core.reset();
      const epO: number[] = [], epA: number[] = [];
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
        const enc = encodeBinSortingObs(obs, obsBuf, noise);
        const o = core.step(obsBuf, engine.dt);
        for (let k = 0; k < 18; k++) epO.push(obsBuf[k]);
        for (let k = 0; k < 8; k++) epA.push(o[k]);
        const act = decodeBinSortingMotorReadout(obs, o, GAINS, tBuf, enc);
        engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
      }
      engine.includeRedTactile = false; engine.targetTactileGeomId = -1;
      const inC = isIn([d.qpos[tAdr], d.qpos[tAdr + 1], d.qpos[tAdr + 2]], BIN_C, 0.135);
      if (inC) {
        obsChunks.push(Float32Array.from(epO));
        actChunks.push(Float32Array.from(epA));
        lens.push(epA.length / 8);
      }
    }
    saveDemos('clear_red', obsChunks, actChunks, lens);
  }
  process.exit(0);
}

main().catch((e) => { console.error(e); process.exit(1); });
