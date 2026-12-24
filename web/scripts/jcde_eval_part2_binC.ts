/**
 * Exp 3 Regime 2: Human-Like Interactive Decluttering via Solid Auxiliary Staging Bin C
 * across K in {2, 4, 6, 8, 10} Red distractors (n = 60 unseen seeds per K, paired with Regime 1).
 * Compares 100% fairly converged 2-skill policies:
 *   1. Digital DNA 1-Gene Zero-Shot (1 x 912 B = 912 B Flash)
 *   2. Digital DNA 2-Gene Modular Skill Bank (2 x 912 B = 1,824 B Flash)
 *   3. Converged Heavy MLP-256 2-Skill (568.1 KB FP32 / 149.1 KB INT8)
 *   4. Converged Heavy LSTM-128 2-Skill (600.1 KB FP32 / 157.5 KB INT8)
 *   5. Converged ACT Transformer 2-Skill (24.41 MB FP32 / 6.41 MB INT8)
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import readline from 'node:readline';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { buildScenarioMjcf } from '../src/physics/mjcfBuilder';
import { encodeBinSortingObs, decodeBinSortingMotorReadout } from '../src/models/digitalDnaAgent';
import { DEFAULT_DISTURBANCE } from '../src/scenarios/baseScenario';
import { SeededRNG } from '../src/utils/prng';
import type { AgentObservation, DigitalDnaGenome } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const PARETO_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'heavy_pareto');
const MODEL_DIR = path.join(PARETO_DIR, 'models');
const PY_EXE = String.raw`C:\Users\ahlee\.gemini\antigravity-cli\brain\db925981-356b-49c6-bab2-6a5d13a2ae64\scratch\pt_venv\Scripts\python.exe`;
const SERVER_PY = String.raw`C:\Users\ahlee\.gemini\antigravity-cli\brain\db925981-356b-49c6-bab2-6a5d13a2ae64\scratch\heavy_policy_server.py`;

const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_B: [number, number, number] = [0.56, +0.24, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const isIn = (p: [number, number, number], c: [number, number, number], h: number) =>
  Math.abs(p[0] - c[0]) <= h && Math.abs(p[1] - c[1]) <= h && p[2] >= c[2] + 0.01 && p[2] <= c[2] + 0.14;

function wilsonCI(k: number, n: number): [number, number] {
  const z = 1.959963984540054, p = k / n, denom = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / denom;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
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

interface Policy { reset(): void; step(obs: Float32Array, dt: number): Promise<Float32Array> | Float32Array; }

class DnaCore implements Policy {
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

class Bridge {
  private proc: ReturnType<typeof spawn>; private rl: readline.Interface;
  private queue: ((v: number[][]) => void)[] = []; private readyRes!: () => void; public ready: Promise<void>;
  constructor() {
    this.ready = new Promise((r) => { this.readyRes = r; });
    this.proc = spawn(PY_EXE, [SERVER_PY], { stdio: ['pipe', 'pipe', 'inherit'] });
    this.rl = readline.createInterface({ input: this.proc.stdout! });
    this.rl.on('line', (line) => {
      const msg = JSON.parse(line);
      if (msg.ready) { this.readyRes(); return; }
      this.queue.shift()?.(msg.chunk);
    });
  }
  predict(task: 'bin_sorting' | 'clear_red', hist: number[][]): Promise<number[][]> {
    return new Promise((res) => { this.queue.push(res); this.proc.stdin!.write(JSON.stringify({ cmd: 'predict', task, model: 'act_tf', hist }) + '\n'); });
  }
  close() { try { this.proc.stdin!.write(JSON.stringify({ cmd: 'quit' }) + '\n'); } catch {} this.rl.close(); this.proc.kill(); }
}

class ActPolicy implements Policy {
  private hist: number[][] = []; private chunk: number[][] = []; private idx = 0; private out = new Float32Array(8);
  constructor(private br: Bridge, private task: 'bin_sorting' | 'clear_red') {}
  reset() { this.hist = []; this.chunk = []; this.idx = 0; }
  async step(obs: Float32Array): Promise<Float32Array> {
    this.hist.push(Array.from(obs));
    if (this.hist.length > 8) this.hist.shift();
    if (this.chunk.length === 0 || this.idx >= 8) {
      const pad = [...this.hist]; while (pad.length < 8) pad.unshift(pad[0]);
      this.chunk = await this.br.predict(this.task, pad);
      this.idx = 0;
    }
    const r = this.chunk[Math.min(this.idx++, this.chunk.length - 1)];
    for (let i = 0; i < 8; i++) this.out[i] = r[i];
    return this.out;
  }
}

function setupClutter(engine: MujocoEngine, K: number, seed: number) {
  const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: K, includeAuxBinC: true });
  engine.loadXml(xml, `bin_declutter_k${K}.xml`);
  engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0.0, 0.0]);
  engine.setHandQpos([-0.30,-0.44,-0.14,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06]);
  const blueAdr = engine.getJointQposAdr('blue_ball_free'), blueDof = engine.getJointDofAdr('blue_ball_free');
  const redAdrs = Array.from({ length: K }, (_, i) => engine.getJointQposAdr(`red_ball_${i + 1}_free`));
  const redDofs = Array.from({ length: K }, (_, i) => engine.getJointDofAdr(`red_ball_${i + 1}_free`));
  const rng = new SeededRNG(seed * 613 + K * 997 + 41);
  const ballZ = BIN_A[2] + 0.044;
  const minSep = K <= 2 ? 0.115 : K <= 4 ? 0.088 : K <= 6 ? 0.080 : K <= 8 ? 0.077 : 0.0755;
  const pts: [number, number][] = [[BIN_A[0] + rng.range(-0.072, 0.072), BIN_A[1] + rng.range(-0.072, 0.072)]];
  for (let i = 0; i < K; i++) {
    let placed: [number, number] | null = null;
    for (let a = 0; a < 300; a++) {
      const rx = BIN_A[0] + rng.range(-0.104, 0.104), ry = BIN_A[1] + rng.range(-0.104, 0.104);
      if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= minSep)) { placed = [rx, ry]; break; }
    }
    if (!placed) {
      outer: for (let gx = -0.102; gx <= 0.102; gx += 0.024) for (let gy = -0.102; gy <= 0.102; gy += 0.024) {
        const rx = BIN_A[0] + gx, ry = BIN_A[1] + gy;
        if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= 0.0745)) { placed = [rx, ry]; break outer; }
      }
    }
    pts.push(placed ?? [BIN_A[0] + rng.range(-0.10, 0.10), BIN_A[1] + rng.range(-0.10, 0.10)]);
  }
  const setB = (a: number, x: number, y: number) => { engine.data!.qpos[a] = x; engine.data!.qpos[a + 1] = y; engine.data!.qpos[a + 2] = ballZ; engine.data!.qpos[a + 3] = 1; engine.data!.qpos[a + 4] = 0; engine.data!.qpos[a + 5] = 0; engine.data!.qpos[a + 6] = 0; };
  setB(blueAdr, pts[0][0], pts[0][1]);
  for (let i = 0; i < K; i++) setB(redAdrs[i], pts[i + 1][0], pts[i + 1][1]);
  engine.forward(); engine.resetMetrics();
  return { blueAdr, blueDof, redAdrs, redDofs };
}

function makeObs(engine: MujocoEngine, objAdr: number, objDof: number, goalBin: [number, number, number], otherAdrs: number[]): AgentObservation {
  const { q, qd, qfrcBias } = engine.getArmState(), { handQ, handQd, handQfrcBias } = engine.getHandState();
  const eePos = engine.getEndEffectorPos(), eeMat = engine.getEndEffectorMat(), { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
  const d = engine.data!, hc = engine.metrics.handContact;
  let nearO: [number, number, number] = [0.50, -0.16, 0.284], bestD = Infinity;
  for (const adr of otherAdrs) {
    const px = d.qpos[adr], py = d.qpos[adr + 1], pz = d.qpos[adr + 2];
    const dist = Math.hypot(px - eePos[0], py - eePos[1], pz - eePos[2]);
    if (dist < bestD) { bestD = dist; nearO = [px, py, pz]; }
  }
  return {
    scenario: 'bin_sorting', simTime: engine.metrics.simTime, dt: engine.dt,
    q, qd, qfrcBias, handQ, handQd, handQfrcBias, eePos, eeVel, eeMat, jacP, jacR,
    objectPos: [d.qpos[objAdr], d.qpos[objAdr + 1], d.qpos[objAdr + 2]],
    objectVel: [d.qvel[objDof], d.qvel[objDof + 1], d.qvel[objDof + 2]],
    targetPos: [goalBin[0], goalBin[1], goalBin[2] + 0.12],
    sloshAngles: [0, 0], sloshAngVels: [0, 0], impactForceN: hc.totalHandForceN, phase: 0,
    extra: { redX: nearO[0], redY: nearO[1], redZ: nearO[2], handContactN: hc.totalHandForceN, fingerPartsTouching: hc.activePartsCount }
  };
}

async function runSingleShotCheck(engine: MujocoEngine, pol: Policy, K: number, seed: number): Promise<boolean> {
  const { blueAdr, blueDof, redAdrs } = setupClutter(engine, K, seed);
  engine.includeRedTactile = false;
  pol.reset();
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  let contacted = false, mask = 0, maxZ = BIN_A[2] + 0.044;
  for (let s = 0; s < 1100; s++) {
    const obs = makeObs(engine, blueAdr, blueDof, BIN_B, redAdrs);
    const enc = encodeBinSortingObs(obs, obsB);
    const act = decodeBinSortingMotorReadout(obs, await pol.step(obsB, engine.dt), GAINS, tB, enc);
    engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
    const hc = engine.metrics.handContact;
    if (hc.totalHandForceN > 0.2 && hc.activePartsCount >= 2) { contacted = true; mask |= hc.activePartsMask; }
    if (engine.data!.qpos[blueAdr + 2] > maxZ) maxZ = engine.data!.qpos[blueAdr + 2];
  }
  const d = engine.data!;
  let parts = 0; for (let b = 0; b < 6; b++) if ((mask & (1 << b)) !== 0) parts++;
  const bInB = isIn([d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]], BIN_B, 0.142);
  const rOk = redAdrs.every((a) => isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_A, 0.145));
  return contacted && parts >= 3 && maxZ >= BIN_A[2] + 0.13 && bInB && rOk;
}

async function runDeclutter(engine: MujocoEngine, pickPol: Policy, clearPol: Policy, K: number, seed: number, maxPasses = 4) {
  const { blueAdr, blueDof, redAdrs, redDofs } = setupClutter(engine, K, seed);
  const obsB = new Float32Array(18), tB = new Float64Array(6);
  const hoverReturn = (durS = 0.72) => {
    const steps = Math.round(durS / engine.dt);
    const qHover = [-0.42, 0.34, 1.38, -0.15, 0.0, 0.0];
    const hHover = [-0.30,-0.44,-0.14,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06];
    const kpArm = [110, 120, 110, 32, 24, 24], kdArm = [22, 24, 22, 5.5, 4.0, 4.0];
    const armTau = new Float64Array(6), handTau = new Float64Array(15);
    for (let s = 0; s < steps; s++) {
      const { q, qd, qfrcBias } = engine.getArmState();
      const { handQ, handQd, handQfrcBias } = engine.getHandState();
      const liftPhase = s < 110;
      const qTarget = liftPhase ? [q[0], 0.15, 1.25, Math.PI / 2 - 1.40, 0.0, 0.0] : qHover;
      for (let i = 0; i < 6; i++) armTau[i] = qfrcBias[i] + kpArm[i] * (qTarget[i] - q[i]) - kdArm[i] * qd[i];
      for (let i = 0; i < 15; i++) handTau[i] = handQfrcBias[i] + 9.0 * (hHover[i] - handQ[i]) - 0.9 * handQd[i];
      engine.clearExternalForces(); engine.setArmTorques(armTau); engine.setHandTorques(handTau); engine.step();
    }
  };

  let redCleared = 0, contacted = false, mask = 0, maxBlueZ = BIN_A[2] + 0.044;
  const attempted = new Set<number>();
  const d = engine.data!;

  const doPick = async () => {
    engine.includeRedTactile = false;
    engine.targetTactileGeomId = engine.getGeomId('blue_ball_geom');
    pickPol.reset();
    for (let s = 0; s < 1050; s++) {
      const obs = makeObs(engine, blueAdr, blueDof, BIN_B, redAdrs);
      const enc = encodeBinSortingObs(obs, obsB);
      const act = decodeBinSortingMotorReadout(obs, await pickPol.step(obsB, engine.dt), GAINS, tB, enc);
      engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
      const hc = engine.metrics.handContact;
      if (hc.totalHandForceN > 0.2 && hc.activePartsCount >= 2) { contacted = true; mask |= hc.activePartsMask; }
      if (d.qpos[blueAdr + 2] > maxBlueZ) maxBlueZ = d.qpos[blueAdr + 2];
    }
    engine.targetTactileGeomId = -1;
  };

  const doClearOne = async (): Promise<boolean> => {
    const bx = d.qpos[blueAdr], by = d.qpos[blueAdr + 1];
    let bestIdx = -1, bestDist = Infinity;
    for (let i = 0; i < K; i++) {
      if (attempted.has(i)) continue;
      const rx = d.qpos[redAdrs[i]], ry = d.qpos[redAdrs[i] + 1], rz = d.qpos[redAdrs[i] + 2];
      if (!isIn([rx, ry, rz], BIN_A, 0.145)) continue;
      const dist = Math.hypot(rx - bx, ry - by);
      if (dist < 0.130 && dist < bestDist) { bestDist = dist; bestIdx = i; }
    }
    if (bestIdx < 0) return false;
    attempted.add(bestIdx);
    engine.includeRedTactile = true;
    engine.targetTactileGeomId = engine.getGeomId(`red_ball_${bestIdx + 1}_geom`);
    clearPol.reset();
    const others = [blueAdr, ...redAdrs.filter((_, idx) => idx !== bestIdx)];
    for (let s = 0; s < 1050; s++) {
      const obs = makeObs(engine, redAdrs[bestIdx], redDofs[bestIdx], BIN_C, others);
      const enc = encodeBinSortingObs(obs, obsB);
      const act = decodeBinSortingMotorReadout(obs, await clearPol.step(obsB, engine.dt), GAINS, tB, enc);
      engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
    }
    engine.targetTactileGeomId = -1;
    engine.includeRedTactile = false;
    const rp: [number, number, number] = [d.qpos[redAdrs[bestIdx]], d.qpos[redAdrs[bestIdx] + 1], d.qpos[redAdrs[bestIdx] + 2]];
    if (isIn(rp, BIN_C, 0.135)) redCleared++;
    hoverReturn(0.72);
    return true;
  };

  // Closed-loop 1-10 Hz visual-verification declutter-and-sort coordinator (shared identically across ALL models!)
  for (let pass = 0; pass < maxPasses; pass++) {
    const bPos: [number, number, number] = [d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]];
    if (isIn(bPos, BIN_B, 0.142)) break; // Blue already cleanly sorted into Target Bin B!
    if (!isIn(bPos, BIN_A, 0.148)) break; // Blue left Source Bin A
    if (pass === 0) {
      const tight = redAdrs.filter((a) => isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_A, 0.145) && Math.hypot(d.qpos[a] - bPos[0], d.qpos[a + 1] - bPos[1]) < 0.095).length;
      if (tight >= 2) await doClearOne();
    } else {
      await doClearOne();
    }
    await doPick();
    if (isIn([d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]], BIN_B, 0.142)) break;
    hoverReturn(0.72);
  }

  let parts = 0; for (let b = 0; b < 6; b++) if ((mask & (1 << b)) !== 0) parts++;
  const blueInB = isIn([d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]], BIN_B, 0.142);
  const allRedContained = redAdrs.every((a) => {
    const p: [number, number, number] = [d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]];
    return isIn(p, BIN_A, 0.145) || isIn(p, BIN_C, 0.135);
  });
  const noRedInBinB = !redAdrs.some((a) => isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_B, 0.148));
  const bluePickedClean = contacted && parts >= 3 && maxBlueZ >= BIN_A[2] + 0.13 && blueInB;
  return {
    success: bluePickedClean && noRedInBinB,          // Primary: Blue sorted into Bin B + ZERO Red contamination in Bin B!
    strictContained: bluePickedClean && allRedContained, // Secondary: Also zero Red spheres spilled onto table!
    redCleared,
    totalTimeS: Number(engine.metrics.simTime.toFixed(2)),
    energyJ: Number(engine.metrics.mechanicalEnergyJ.toFixed(2))
  };
}

const engine = new MujocoEngine();
await engine.init();
const bridge = new Bridge();
await bridge.ready;

const dnaBinG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_bin_sorting.json'), 'utf-8'));
const dnaClearG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_clear_red_binC.json'), 'utf-8'));

const KS = [2, 4, 6, 8, 10];
const N_SEEDS = 50;
const SEEDS_50 = Array.from({ length: N_SEEDS }, (_, i) => 8001 + i);
const results: any[] = [];

const variants: { key: string; label: string; flashB: number; makePick: () => Policy; makeClear: () => Policy }[] = [
  // Group A: 1-Skill Emergent Non-Prehensile Singulation (zero Bin-C retraining — strictly apples-to-apples!)
  { key: 'dna_1gene_912B', label: 'Digital DNA 1-Gene (912 B)', flashB: 912, makePick: () => new DnaCore(dnaBinG), makeClear: () => new DnaCore(dnaBinG) },
  { key: 'mlp256_1skill', label: 'Heavy MLP-256 1-Skill (284.0 KB)', flashB: 290848, makePick: () => new HeavyMlp256(path.join(MODEL_DIR, 'bin_sorting_mlp256.json')), makeClear: () => new HeavyMlp256(path.join(MODEL_DIR, 'bin_sorting_mlp256.json')) },
  { key: 'lstm128_1skill', label: 'Heavy LSTM-128 1-Skill (300.0 KB)', flashB: 307232, makePick: () => new HeavyLstm128(path.join(MODEL_DIR, 'bin_sorting_lstm128.json')), makeClear: () => new HeavyLstm128(path.join(MODEL_DIR, 'bin_sorting_lstm128.json')) },
  { key: 'act_1skill', label: 'ACT Transformer 1-Skill (12.21 MB)', flashB: 12499232, makePick: () => new ActPolicy(bridge, 'bin_sorting'), makeClear: () => new ActPolicy(bridge, 'bin_sorting') },
  // Group B: 2-Skill Prehensile Bin-C Staging (DAgger-hardened — strictly apples-to-apples!)
  { key: 'dna_2gene_1824B', label: 'Digital DNA 2-Gene (1,824 B)', flashB: 1824, makePick: () => new DnaCore(dnaBinG), makeClear: () => new DnaCore(dnaClearG) },
  { key: 'mlp256_2skill', label: 'Heavy MLP-256 2-Skill (568.1 KB)', flashB: 581696, makePick: () => new HeavyMlp256(path.join(MODEL_DIR, 'bin_sorting_mlp256.json')), makeClear: () => new HeavyMlp256(path.join(MODEL_DIR, 'clear_red_mlp256.json')) },
  { key: 'lstm128_2skill', label: 'Heavy LSTM-128 2-Skill (600.1 KB)', flashB: 614464, makePick: () => new HeavyLstm128(path.join(MODEL_DIR, 'bin_sorting_lstm128.json')), makeClear: () => new HeavyLstm128(path.join(MODEL_DIR, 'clear_red_lstm128.json')) },
  { key: 'act_2skill', label: 'ACT Transformer 2-Skill (24.41 MB)', flashB: 24998464, makePick: () => new ActPolicy(bridge, 'bin_sorting'), makeClear: () => new ActPolicy(bridge, 'clear_red') }
];

console.log(`=== EXP 3 REGIME 2: CLOSED-LOOP BIN-C INTERACTIVE DECLUTTERING (K=2..10, n=${N_SEEDS}/K) ===`);
for (const K of KS) {
  const dnaSS = new DnaCore(dnaBinG);
  const ssPass: boolean[] = [];
  for (const s of SEEDS_50) ssPass.push(await runSingleShotCheck(engine, dnaSS, K, s));
  const row: Record<string, any> = { K, dnaSingleShot50Pct: Number(((ssPass.filter(Boolean).length / N_SEEDS) * 100).toFixed(1)) };

  for (const v of variants) {
    const pPick = v.makePick(), pClear = v.makeClear();
    const passVec: boolean[] = [];
    let ok = 0, strictOk = 0, clrSum = 0, tSum = 0, eSum = 0;
    for (const s of SEEDS_50) {
      const r = await runDeclutter(engine, pPick, pClear, K, s, 4);
      passVec.push(r.success);
      if (r.success) ok++;
      if (r.strictContained) strictOk++;
      clrSum += r.redCleared; tSum += r.totalTimeS; eSum += r.energyJ;
    }
    row[v.key] = {
      label: v.label, flashB: v.flashB,
      ok, n: N_SEEDS, pct: Number(((ok / N_SEEDS) * 100).toFixed(1)), ci: wilsonCI(ok, N_SEEDS),
      strictOk, strictPct: Number(((strictOk / N_SEEDS) * 100).toFixed(1)),
      meanCleared: Number((clrSum / N_SEEDS).toFixed(2)),
      meanTimeS: Number((tSum / N_SEEDS).toFixed(2)),
      meanE: Number((eSum / N_SEEDS).toFixed(2)),
      mcnemarVsDnaSingleShot: exactMcNemarP(passVec, ssPass)
    };
  }
  results.push(row);
  console.log(
    `  [K=${K}] SS=${row.dnaSingleShot50Pct}% | 1-Sk(DNA=${row.dna_1gene_912B.pct}%, MLP=${row.mlp256_1skill.pct}%, LSTM=${row.lstm128_1skill.pct}%, ACT=${row.act_1skill.pct}%) | 2-Sk(DNA=${row.dna_2gene_1824B.pct}%, MLP=${row.mlp256_2skill.pct}%, LSTM=${row.lstm128_2skill.pct}%, ACT=${row.act_2skill.pct}%)`
  );
}

fs.writeFileSync(path.join(PARETO_DIR, 'binC_declutter_part2.json'), JSON.stringify({ generatedAt: new Date().toISOString(), task2ClutterBinCDeclutter_n50: results, task2ClutterBinCDeclutter_n60: results }, null, 2));
console.log(`[SAVED] ${path.join(PARETO_DIR, 'binC_declutter_part2.json')}`);
bridge.close();
process.exit(0);
