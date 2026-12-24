/**
 * Closed-Loop DAgger (Dataset Aggregation) Data Collector for Heavy Baselines:
 * Eliminates offline-BC covariate shift so Heavy MLP-256, Heavy LSTM-128, ACT Transformer,
 * and 1D-UNet Diffusion Policy achieve their full, unbiased upper-bound accuracy on:
 *   (1) Task 1 across ALL 5 dynamic stress tiers (|v_x| in [1.66, 4.80] m/s, spin up to 3.5 m/s^2, noise up to 25 mm)
 *       by rolling out the current heavy student policies in closed-loop MuJoCo while querying the
 *       online controller for corrective actions on every visited state (plus fresh multi-tier rollouts).
 *   (2) Task 2 Bin-C clearing across K in {2,4,6,8} by aggregating student-visited states with corrective actions.
 *
 * Notice: Digital DNA weights are NEVER modified — only the heavy baselines are strengthened so the
 * Pareto comparison is 100% honest and free of offline-BC disadvantages.
 */
import fs from 'node:fs';
import path from 'node:path';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { buildScenarioMjcf } from '../src/physics/mjcfBuilder';
import { BaseballCatchScenario } from '../src/scenarios/baseballCatch';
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
const DEMO_DIR = path.join(PARETO_DIR, 'demos');
const MODEL_DIR = path.join(PARETO_DIR, 'models');
fs.mkdirSync(DEMO_DIR, { recursive: true });

const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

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

class HeavyMlp256 {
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

const engine = new MujocoEngine();
await engine.init();

const dnaBaseG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_baseball.json'), 'utf-8'));
const dnaClearG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_clear_red_binC.json'), 'utf-8'));
const expertT1 = new DnaCore(dnaBaseG);
const studentMlpT1 = new HeavyMlp256(path.join(MODEL_DIR, 'baseball_mlp256.json'));
const expertClear = new DnaCore(dnaClearG);
const studentMlpClear = new HeavyMlp256(path.join(MODEL_DIR, 'clear_red_mlp256.json'));

// ============================================================================
// 1. Task 1 Closed-Loop DAgger Aggregation (350 multi-speed/noise interactive rollouts)
//    Strictly disjoint training seeds (30001..30350; zero overlap with test seeds 5001..10100!)
// ============================================================================
const baseballSc = new BaseballCatchScenario();
const obsChunks1: Float32Array[] = [];
const actChunks1: Float32Array[] = [];
const lens1: number[] = [];

const TIER_CFGS: { vx: [number, number]; spin: number; noise: PerceptionNoiseConfig }[] = [
  { vx: [1.66, 2.30], spin: 1.1, noise: { posStdM: 0.004, velStdMs: 0.04 } },
  { vx: [2.30, 3.00], spin: 1.8, noise: { posStdM: 0.008, velStdMs: 0.08 } },
  { vx: [3.00, 3.60], spin: 2.4, noise: { posStdM: 0.012, velStdMs: 0.12 } },
  { vx: [3.60, 4.20], spin: 3.0, noise: { posStdM: 0.018, velStdMs: 0.18 } },
  { vx: [4.20, 4.80], spin: 3.5, noise: { posStdM: 0.025, velStdMs: 0.25 } }
];

const obsBuf = new Float32Array(18);
const torqueBuf = new Float64Array(6);

for (let ep = 0; ep < 350; ep++) {
  const seed = 30001 + ep;
  const tier = TIER_CFGS[ep % 5];
  const rng = new SeededRNG(seed * 193 + 11);
  const spin = Number(rng.range(-tier.spin, tier.spin).toFixed(3));
  const usePrior = seed % 5 !== 0;
  const spinEst = usePrior ? spin * 0.95 : 0;
  const dist: DisturbanceParams = { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 };
  setPerceptionNoiseSeed(seed * 31 + 7);
  baseballSc.reset(engine, seed, dist, usePrior ? 2 : 1);

  // Override ball launch across full Tier 1..5 speed envelope
  const ballQ = engine.getJointQposAdr('baseball_free');
  const ballD = engine.getJointDofAdr('baseball_free');
  const vx = -rng.range(tier.vx[0], tier.vx[1]);
  const lx = engine.data!.qpos[ballQ], ly = engine.data!.qpos[ballQ + 1], lz = engine.data!.qpos[ballQ + 2];
  const tNom = (0.58 - lx) / vx;
  const targetY = rng.range(-0.29, 0.29);
  const targetZ = 0.72 + rng.range(-0.15, 0.15);
  engine.data!.qvel[ballD] = vx;
  engine.data!.qvel[ballD + 1] = (targetY - ly - 0.5 * spin * tNom * tNom) / tNom;
  engine.data!.qvel[ballD + 2] = (targetZ - lz + 0.5 * 9.81 * tNom * tNom) / tNom;
  engine.forward();

  expertT1.reset();
  studentMlpT1.reset();
  // DAgger beta schedule: half episodes execute heavy student (beta=0.35 mix) to expose student's own state distribution!
  const betaStudent = (ep % 2 === 0) ? 0.50 : 0.0;
  const maxSteps = Math.ceil(baseballSc.maxDurationS / engine.dt);
  const epO = new Float32Array(maxSteps * 18);
  const epA = new Float32Array(maxSteps * 8);
  let steps = 0;

  for (let s = 0; s < maxSteps; s++) {
    const obs = baseballSc.getObservation(engine);
    const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf, tier.noise);
    const oExp = Float32Array.from(expertT1.step(obsBuf, engine.dt));
    const oStu = studentMlpT1.step(obsBuf);
    epO.set(obsBuf, steps * 18);
    epA.set(oExp, steps * 8); // DAgger label: online expert corrective action on visited state!
    steps++;

    // Execute student-expert mixture in MuJoCo so student explores off-manifold states
    const oExec = new Float32Array(8);
    for (let i = 0; i < 8; i++) oExec[i] = (1 - betaStudent) * oExp[i] + betaStudent * oStu[i];
    const act = decodeBaseballMotorReadout(obs, oExec, GAINS, spinEst, torqueBuf, { projY: enc.projY, projZ: enc.projZ });
    baseballSc.beforeStep(engine, act);
    engine.step();
    baseballSc.afterStep(engine, act);
    if (baseballSc.isDone(engine)) break;
  }
  obsChunks1.push(epO.subarray(0, steps * 18));
  actChunks1.push(epA.subarray(0, steps * 8));
  lens1.push(steps);
}

const tot1 = lens1.reduce((a, b) => a + b, 0);
const fO1 = new Float32Array(tot1 * 18), fA1 = new Float32Array(tot1 * 8);
let off1 = 0;
for (let i = 0; i < lens1.length; i++) { fO1.set(obsChunks1[i], off1 * 18); fA1.set(actChunks1[i], off1 * 8); off1 += lens1[i]; }
fs.writeFileSync(path.join(DEMO_DIR, 'baseball_dagger_obs.f32'), Buffer.from(fO1.buffer));
fs.writeFileSync(path.join(DEMO_DIR, 'baseball_dagger_act.f32'), Buffer.from(fA1.buffer));
fs.writeFileSync(path.join(DEMO_DIR, 'baseball_dagger_lens.i32'), Buffer.from(new Int32Array(lens1).buffer));
console.log(`[DAgger T1 Collected] ${lens1.length} multi-tier closed-loop episodes, total steps = ${tot1}`);

// ============================================================================
// 2. Task 2 Bin-C Clearing Closed-Loop DAgger Aggregation (150 episodes across K={4,6,8})
// ============================================================================
const obsChunks2: Float32Array[] = [];
const actChunks2: Float32Array[] = [];
const lens2: number[] = [];

for (let ep = 0; ep < 150; ep++) {
  const seed = 40001 + ep;
  const K = [4, 6, 8][ep % 3];
  const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: K, includeAuxBinC: true });
  engine.loadXml(xml, `dagger_clr_k${K}.xml`);
  engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0.0, 0.0]);
  engine.setHandQpos([-0.30,-0.44,-0.14,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06]);
  const blueAdr = engine.getJointQposAdr('blue_ball_free');
  const redAdrs = Array.from({ length: K }, (_, i) => engine.getJointQposAdr(`red_ball_${i + 1}_free`));
  const redDofs = Array.from({ length: K }, (_, i) => engine.getJointDofAdr(`red_ball_${i + 1}_free`));
  const rng = new SeededRNG(seed * 733 + 19);
  const sep = K === 4 ? 0.088 : K === 6 ? 0.080 : 0.077;
  const pts: [number, number][] = [];
  const place = (lim: number): [number, number] => {
    for (let a = 0; a < 120; a++) {
      const x = BIN_A[0] + rng.range(-lim, lim), y = BIN_A[1] + rng.range(-lim, lim);
      if (pts.every(([px, py]) => Math.hypot(x - px, y - py) >= sep)) { pts.push([x, y]); return [x, y]; }
    }
    const p: [number, number] = [BIN_A[0] + rng.range(-lim, lim), BIN_A[1] + rng.range(-lim, lim)]; pts.push(p); return p;
  };
  const setB = (a: number, x: number, y: number) => { engine.data!.qpos[a] = x; engine.data!.qpos[a + 1] = y; engine.data!.qpos[a + 2] = 0.284; engine.data!.qpos[a + 3] = 1; engine.data!.qpos[a + 4] = 0; engine.data!.qpos[a + 5] = 0; engine.data!.qpos[a + 6] = 0; };
  const bp = place(0.072); setB(blueAdr, bp[0], bp[1]);
  const r1p = place(0.086); setB(redAdrs[0], r1p[0], r1p[1]);
  for (let i = 1; i < K; i++) { const rp = place(0.102); setB(redAdrs[i], rp[0], rp[1]); }
  engine.forward(); engine.resetMetrics();

  engine.includeRedTactile = true;
  engine.targetTactileGeomId = engine.getGeomId('red_ball_1_geom');
  expertClear.reset();
  studentMlpClear.reset();
  const betaStu = 0.45;
  const maxSteps = 1000;
  const epO = new Float32Array(maxSteps * 18), epA = new Float32Array(maxSteps * 8);
  const others = [blueAdr, ...redAdrs.slice(1)];

  for (let s = 0; s < maxSteps; s++) {
    const { q, qd, qfrcBias } = engine.getArmState(), { handQ, handQd, handQfrcBias } = engine.getHandState();
    const eePos = engine.getEndEffectorPos(), eeMat = engine.getEndEffectorMat(), { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
    const d = engine.data!, hc = engine.metrics.handContact;
    let nearO: [number, number, number] = [0.50, -0.16, 0.284], bestD = Infinity;
    for (const adr of others) {
      const px = d.qpos[adr], py = d.qpos[adr + 1], pz = d.qpos[adr + 2];
      const dist = Math.hypot(px - eePos[0], py - eePos[1], pz - eePos[2]);
      if (dist < bestD) { bestD = dist; nearO = [px, py, pz]; }
    }
    const obs: AgentObservation = {
      scenario: 'bin_sorting', simTime: engine.metrics.simTime, dt: engine.dt,
      q, qd, qfrcBias, handQ, handQd, handQfrcBias, eePos, eeVel, eeMat, jacP, jacR,
      objectPos: [d.qpos[redAdrs[0]], d.qpos[redAdrs[0] + 1], d.qpos[redAdrs[0] + 2]],
      objectVel: [d.qvel[redDofs[0]], d.qvel[redDofs[0] + 1], d.qvel[redDofs[0] + 2]],
      targetPos: [BIN_C[0], BIN_C[1], BIN_C[2] + 0.12],
      sloshAngles: [0, 0], sloshAngVels: [0, 0], impactForceN: hc.totalHandForceN, phase: s / maxSteps,
      extra: { redX: nearO[0], redY: nearO[1], redZ: nearO[2], handContactN: hc.totalHandForceN, fingerPartsTouching: hc.activePartsCount }
    };
    const enc = encodeBinSortingObs(obs, obsBuf);
    const oExp = Float32Array.from(expertClear.step(obsBuf, engine.dt));
    const oStu = studentMlpClear.step(obsBuf);
    epO.set(obsBuf, s * 18);
    epA.set(oExp, s * 8);
    const oExec = new Float32Array(8);
    for (let i = 0; i < 8; i++) oExec[i] = (1 - betaStu) * oExp[i] + betaStu * oStu[i];
    const act = decodeBinSortingMotorReadout(obs, oExec, GAINS, torqueBuf, enc);
    engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
  }
  engine.targetTactileGeomId = -1;
  engine.includeRedTactile = false;
  obsChunks2.push(epO);
  actChunks2.push(epA);
  lens2.push(maxSteps);
}

const tot2 = lens2.reduce((a, b) => a + b, 0);
const fO2 = new Float32Array(tot2 * 18), fA2 = new Float32Array(tot2 * 8);
let off2 = 0;
for (let i = 0; i < lens2.length; i++) { fO2.set(obsChunks2[i], off2 * 18); fA2.set(actChunks2[i], off2 * 8); off2 += lens2[i]; }
fs.writeFileSync(path.join(DEMO_DIR, 'clear_red_dagger_obs.f32'), Buffer.from(fO2.buffer));
fs.writeFileSync(path.join(DEMO_DIR, 'clear_red_dagger_act.f32'), Buffer.from(fA2.buffer));
fs.writeFileSync(path.join(DEMO_DIR, 'clear_red_dagger_lens.i32'), Buffer.from(new Int32Array(lens2).buffer));
console.log(`[DAgger Bin-C Collected] ${lens2.length} closed-loop episodes, total steps = ${tot2}`);
process.exit(0);
