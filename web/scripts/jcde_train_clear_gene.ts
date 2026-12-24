/**
 * Tests Zero-Shot Universal Reuse of the single 912-byte Digital DNA gene (dna_bin_sorting.json)
 * for clearing obstructing Red spheres from Bin A -> Auxiliary Staging Bin C, AND trains a dedicated
 * 728-active-param (912 B W8A32) `clear_red_to_bin_C` skill gene via SPG-NES so we can rigorously
 * compare BOTH:
 *   - 1-Gene Universal Egocentric Bank (1 x 912 B = 912 B Flash)
 *   - 2-Gene Modular Skill Bank (2 x 912 B = 1,824 B Flash)
 */
import fs from 'node:fs';
import path from 'node:path';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { buildScenarioMjcf } from '../src/physics/mjcfBuilder';
import {
  encodeBinSortingObs,
  decodeBinSortingMotorReadout,
  setPerceptionNoiseSeed,
  type PerceptionNoiseConfig
} from '../src/models/digitalDnaAgent';
import { DEFAULT_DISTURBANCE } from '../src/scenarios/baseScenario';
import { SeededRNG } from '../src/utils/prng';
import type { AgentObservation, DigitalDnaGenome } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const OUT_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'heavy_pareto');
fs.mkdirSync(OUT_DIR, { recursive: true });

const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_B: [number, number, number] = [0.56, +0.24, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];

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

class DnaCore {
  v = new Float64Array(16);
  h = new Float64Array(8);
  out = new Float32Array(8);
  readonly cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  constructor(public g: DigitalDnaGenome) {}
  reset() { this.v.fill(0); this.h.fill(0); }
  step(obs: Float32Array, dt: number): Float32Array {
    const w = this.g.weights;
    for (let i = 0; i < 16; i++) {
      let pre = w.b_soma[i];
      const rp = i * 18;
      for (let j = 0; j < 18; j++) pre += w.W_phys[rp + j] * obs[j];
      const rm = i * 8;
      for (let k = 0; k < 8; k++) pre += w.W_mem[rm + k] * this.h[k];
      const tau = Math.max(dt, w.tau_m[i]);
      this.v[i] += (dt / tau) * (-this.v[i] + Math.tanh(pre));
    }
    for (let k = 0; k < 8; k++) {
      let proj = this.cues[k];
      const re = k * 16;
      for (let i = 0; i < 16; i++) proj += w.W_elig[re + i] * this.v[i];
      const dh = -w.alpha_mem[k] * this.h[k] + w.beta_mem[k] * Math.tanh(proj);
      this.h[k] = clamp(this.h[k] + dt * dh, -3, 3);
    }
    for (let o = 0; o < 8; o++) {
      let s = w.b_out[o];
      const ro = o * 16;
      for (let i = 0; i < 16; i++) s += w.W_out[ro + i] * this.v[i];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

function isInsideBox(pos: [number, number, number], center: [number, number, number], half = 0.125): boolean {
  return Math.abs(pos[0] - center[0]) <= half && Math.abs(pos[1] - center[1]) <= half && pos[2] >= center[2] + 0.01 && pos[2] <= center[2] + 0.12;
}

function buildObsForObject(
  engine: MujocoEngine,
  targetBallAdr: number,
  targetBallDof: number,
  goalBin: [number, number, number],
  otherBallAdrs: number[]
): AgentObservation {
  const { q, qd, qfrcBias } = engine.getArmState();
  const { handQ, handQd, handQfrcBias } = engine.getHandState();
  const eePos = engine.getEndEffectorPos();
  const eeMat = engine.getEndEffectorMat();
  const { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
  const d = engine.data!;
  const objPos: [number, number, number] = [d.qpos[targetBallAdr], d.qpos[targetBallAdr + 1], d.qpos[targetBallAdr + 2]];
  const objVel: [number, number, number] = [d.qvel[targetBallDof], d.qvel[targetBallDof + 1], d.qvel[targetBallDof + 2]];
  let nearOther: [number, number, number] = [0.50, -0.16, 0.284];
  let bestD = Infinity;
  for (const adr of otherBallAdrs) {
    const px = d.qpos[adr], py = d.qpos[adr + 1], pz = d.qpos[adr + 2];
    const dist = Math.hypot(px - eePos[0], py - eePos[1], pz - eePos[2]);
    if (dist < bestD) { bestD = dist; nearOther = [px, py, pz]; }
  }
  const hc = engine.metrics.handContact;
  return {
    scenario: 'bin_sorting',
    simTime: engine.metrics.simTime,
    dt: engine.dt,
    q, qd, qfrcBias, handQ, handQd, handQfrcBias,
    eePos, eeVel, eeMat, jacP, jacR,
    objectPos: objPos,
    objectVel: objVel,
    targetPos: [goalBin[0], goalBin[1], goalBin[2] + 0.12],
    sloshAngles: [0, 0], sloshAngVels: [0, 0],
    impactForceN: hc.totalHandForceN,
    phase: Math.min(1, engine.metrics.simTime / 2.2),
    extra: {
      redX: nearOther[0], redY: nearOther[1], redZ: nearOther[2],
      binSourceX: BIN_A[0], binSourceY: BIN_A[1],
      binTargetX: goalBin[0], binTargetY: goalBin[1], binFloorZ: goalBin[2],
      handContactN: hc.totalHandForceN, fingerPartsTouching: hc.activePartsCount
    }
  };
}

/**
 * Evaluates a single Red -> Bin C clearing rollout (mirrorY=true tests zero-shot Y-mirrored universal
 * reuse of the nominal Bin A->B gene; mirrorY=false tests raw egocentric reuse or dedicated Bin C gene).
 */
function evalClearRollout(
  engine: MujocoEngine,
  core: DnaCore,
  seed: number,
  opts: { mirrorY?: boolean; noise?: PerceptionNoiseConfig } = {}
) {
  const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: 4, includeAuxBinC: true });
  engine.loadXml(xml, 'bin_clear_k4_binC.xml');
  engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0.0, 0.0]);
  engine.setHandQpos([-0.30, -0.44, -0.14, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06]);

  const blueAdr = engine.getJointQposAdr('blue_ball_free');
  const redAdrs = [1, 2, 3, 4].map((i) => engine.getJointQposAdr(`red_ball_${i}_free`));
  const redDofs = [1, 2, 3, 4].map((i) => engine.getJointDofAdr(`red_ball_${i}_free`));

  const rng = new SeededRNG(seed * 733 + 19);
  const ballZ = BIN_A[2] + 0.044;
  const pts: [number, number][] = [];
  const place = (lim: number, minSep: number): [number, number] => {
    for (let a = 0; a < 80; a++) {
      const x = BIN_A[0] + rng.range(-lim, lim);
      const y = BIN_A[1] + rng.range(-lim, lim);
      if (pts.every(([px, py]) => Math.hypot(x - px, y - py) >= minSep)) {
        pts.push([x, y]);
        return [x, y];
      }
    }
    const p: [number, number] = [BIN_A[0] + rng.range(-lim, lim), BIN_A[1] + rng.range(-lim, lim)];
    pts.push(p);
    return p;
  };
  const setBall = (adr: number, x: number, y: number) => {
    const d = engine.data!;
    d.qpos[adr] = x; d.qpos[adr + 1] = y; d.qpos[adr + 2] = ballZ;
    d.qpos[adr + 3] = 1; d.qpos[adr + 4] = 0; d.qpos[adr + 5] = 0; d.qpos[adr + 6] = 0;
  };
  // Spawn Blue ball and target Red #1 inside Bin A + 3 other Red balls
  const bp = place(0.072, 0.092);
  setBall(blueAdr, bp[0], bp[1]);
  const r1p = place(0.082, 0.090);
  setBall(redAdrs[0], r1p[0], r1p[1]);
  for (let i = 1; i < 4; i++) {
    const rp = place(0.102, 0.086);
    setBall(redAdrs[i], rp[0], rp[1]);
  }
  engine.forward();
  engine.resetMetrics();
  core.reset();
  setPerceptionNoiseSeed(seed * 29 + 5);

  const obsBuf = new Float32Array(18);
  const torqueBuf = new Float64Array(6);
  const gains = { kpTask: 440, kdTask: 48, kdJoint: 14 };
  let minD = Infinity, maxZ = ballZ, partsMask = 0, contacted = false;
  let preSum = 0, preCnt = 0, postSum = 0, postCnt = 0, overCSum = 0, overCCnt = 0;
  const maxSteps = Math.ceil(2.20 / engine.dt);
  const others = [blueAdr, redAdrs[1], redAdrs[2], redAdrs[3]];

  for (let s = 0; s < maxSteps; s++) {
    const obs = buildObsForObject(engine, redAdrs[0], redDofs[0], BIN_C, others);
    const enc = encodeBinSortingObs(obs, obsBuf, opts.noise);
    if (opts.mirrorY) {
      // Egocentric lateral-direction mirror: maps Bin A->Bin C (-Y travel) into nominal Bin A->Bin B (+Y travel)!
      obsBuf[1] = -obsBuf[1];
      obsBuf[4] = -obsBuf[4];
      obsBuf[7] = -obsBuf[7];
      obsBuf[15] = clamp((-0.44 - obs.eePos[1]) / 0.32, -2, 2);
    }
    const o = core.step(obsBuf, engine.dt);
    const oUse = opts.mirrorY ? Float32Array.from(o) : o;
    if (opts.mirrorY) oUse[1] = -oUse[1];
    const act = decodeBinSortingMotorReadout(obs, oUse, gains, torqueBuf, enc);
    engine.clearExternalForces();
    engine.setArmTorques(act.torques);
    engine.setHandTorques(act.handTorques);
    const cNow = act.handGraspClosure ?? 0;
    const dObj = Math.hypot(obs.objectPos[0] - obs.eePos[0], obs.objectPos[1] - obs.eePos[1], obs.objectPos[2] - (obs.eePos[2] - 0.042));
    const dOverC = Math.hypot(obs.objectPos[0] - BIN_C[0], obs.objectPos[1] - BIN_C[1]);
    if (dObj < minD) minD = dObj;
    if (!contacted && dObj > 0.055) { preSum += cNow; preCnt++; }
    else if (contacted && dOverC < 0.145 && maxZ >= BIN_A[2] + 0.12) { overCSum += cNow; overCCnt++; }
    else if (contacted) { postSum += cNow; postCnt++; }
    engine.step();
    const hc = engine.metrics.handContact;
    if (hc.totalHandForceN > 0.2 && hc.activePartsCount >= 2) {
      contacted = true;
      partsMask |= hc.activePartsMask;
    }
    const rz = engine.data!.qpos[redAdrs[0] + 2];
    if (rz > maxZ) maxZ = rz;
  }

  const d = engine.data!;
  const rEnd: [number, number, number] = [d.qpos[redAdrs[0]], d.qpos[redAdrs[0] + 1], d.qpos[redAdrs[0] + 2]];
  const bEnd: [number, number, number] = [d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]];
  const inC = isInsideBox(rEnd, BIN_C, 0.130);
  const blueSafe = isInsideBox(bEnd, BIN_A, 0.145);
  let parts = 0;
  for (let b = 0; b < 6; b++) if ((partsMask & (1 << b)) !== 0) parts++;
  const lifted = contacted && maxZ >= BIN_A[2] + 0.13;
  const success = contacted && parts >= 3 && lifted && inC && blueSafe;
  const distC = Math.hypot(rEnd[0] - BIN_C[0], rEnd[1] - BIN_C[1]);
  const preC = preCnt > 0 ? preSum / preCnt : 0;
  const postC = postCnt > 0 ? postSum / postCnt : 0;
  const overCOpen = overCCnt > 0 ? Math.max(0, 1.0 - overCSum / overCCnt) : 0;
  const holdPenalty = lifted ? 130 * Math.max(0, rEnd[2] - 0.33) : 0;
  const fitness =
    -30 * minD - 28 * Math.max(0, preC - 0.28) + 14 * Math.min(1, postC) * (contacted ? 1 : 0.15)
    + 5.2 * parts + (contacted && parts >= 3 ? 26 : 0) + 140 * Math.min(0.20, maxZ - ballZ)
    + (lifted ? 32 : 0) - 125 * distC + 65 * overCOpen - holdPenalty + (inC ? 155 : 0) - (blueSafe ? 0 : 60)
    - (rEnd[2] < 0.12 ? 25 : 0) - 0.04 * engine.metrics.mechanicalEnergyJ;
  return { success, inC, blueSafe, lifted, parts, fitness, energyJ: engine.metrics.mechanicalEnergyJ };
}

const engine = new MujocoEngine();
await engine.init();
engine.includeRedTactile = true;

const nomBinGenome: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_bin_sorting.json'), 'utf-8'));
const nomCore = new DnaCore(nomBinGenome);

// 1. Test ZERO-SHOT Universal Reuse (Raw vs Y-Mirrored) on 20 unseen seeds (9101..9120)
let rawOk = 0, mirOk = 0;
for (let s = 9101; s <= 9120; s++) {
  if (evalClearRollout(engine, nomCore, s, { mirrorY: false }).success) rawOk++;
  if (evalClearRollout(engine, nomCore, s, { mirrorY: true }).success) mirOk++;
}
console.log(`[Zero-Shot Single 912 B Gene Reuse on Red->Bin C (20 unseen seeds)] Raw: ${rawOk}/20 (${rawOk*5}%) | Y-Mirrored Egocentric: ${mirOk}/20 (${mirOk*5}%)`);

// 2. Train Dedicated 912 B `clear_red_to_bin_C` Skill Gene via SPG-NES (warm-started from nominal bin gene, 25 gens)
const LEARNABLE: (keyof DigitalDnaGenome['weights'])[] = ['W_phys', 'W_mem', 'b_soma', 'W_elig', 'W_out', 'b_out'];
const BOUNDS: Record<string, [number, number]> = { W_phys: [-2.5, 2.5], W_mem: [-2.0, 2.0], b_soma: [-1.6, 1.6], W_elig: [-2.0, 2.0], W_out: [-2.8, 2.8], b_out: [-2.2, 2.2] };
const pack = (g: DigitalDnaGenome) => Float64Array.from(LEARNABLE.flatMap((k) => g.weights[k]));
const unpack = (base: DigitalDnaGenome, vec: Float64Array): DigitalDnaGenome => {
  const g: DigitalDnaGenome = JSON.parse(JSON.stringify(base));
  let idx = 0;
  for (const k of LEARNABLE) {
    const [lo, hi] = BOUNDS[k];
    g.weights[k] = g.weights[k].map(() => Number(clamp(vec[idx++], lo, hi).toFixed(4)));
  }
  return g;
};

// Warm-start from existing dna_clear_red_binC.json (polish release over Bin C!) if present
const existingClearPath = path.join(ROOT, 'presets', 'dna_clear_red_binC.json');
const warmStartGenome: DigitalDnaGenome = fs.existsSync(existingClearPath)
  ? JSON.parse(fs.readFileSync(existingClearPath, 'utf-8'))
  : JSON.parse(JSON.stringify(nomBinGenome));
if (!fs.existsSync(existingClearPath)) {
  for (let i = 0; i < 16; i++) warmStartGenome.weights.W_phys[i * 18 + 4] *= -1.0;
}
let mean = pack(warmStartGenome);
const D = mean.length;
const mAdam = new Float64Array(D), vAdam = new Float64Array(D);
const rng = new FastRng(20261225);
const valSeeds = Array.from({ length: 16 }, (_, i) => 9301 + i);
let eliteVec = Float64Array.from(mean);
let eliteValOk = -1, eliteValFit = -1e9;
const P = 14, POP = 2 * P;
const uRank = Array.from({ length: POP }, (_, r) => Math.max(0, Math.log(POP / 2 + 1) - Math.log(r + 1)));
const uSum = uRank.reduce((a, b) => a + b, 0);
const uCentered = uRank.map((u) => u / uSum - 1 / POP);

const evalVal = (vec: Float64Array) => {
  const c = new DnaCore(unpack(nomBinGenome, vec));
  let ok = 0, fit = 0;
  for (const s of valSeeds) {
    const r = evalClearRollout(engine, c, s, { mirrorY: false });
    if (r.success) ok++;
    fit += r.fitness;
  }
  return { ok, fit: fit / valSeeds.length };
};

const initV = evalVal(mean);
eliteValOk = initV.ok; eliteValFit = initV.fit;
console.log(`[Dedicated Bin-C Gene Generalization Polish] Gen 0 val: ${initV.ok}/${valSeeds.length}, fit=${initV.fit.toFixed(1)}`);

let sigma = 0.055;
const MAX_GENS = 16;
for (let gen = 1; gen <= MAX_GENS; gen++) {
  // Strictly fresh unseen seeds every generation (zero overlap with valSeeds or test seeds 9101..9120!)
  const batch = [6000 + gen * 4, 6000 + gen * 4 + 1, 6000 + gen * 4 + 2, 6000 + gen * 4 + 3];
  const epsList: Float64Array[] = [];
  const cands: { idx: number; sign: number; fit: number; vec: Float64Array }[] = [];
  for (let p = 0; p < P; p++) {
    const eps = new Float64Array(D);
    for (let d = 0; d < D; d++) eps[d] = rng.gaussian();
    epsList.push(eps);
    for (const sign of [1, -1]) {
      const v = new Float64Array(D);
      let l2 = 0;
      for (let d = 0; d < D; d++) { v[d] = mean[d] + sign * sigma * eps[d]; l2 += v[d] * v[d]; }
      const c = new DnaCore(unpack(nomBinGenome, v));
      let f = 0;
      for (let bi = 0; bi < batch.length; bi++) {
        const noise = (bi === batch.length - 1) ? { posStdM: 0.006, velStdMs: 0.06 } : undefined;
        f += evalClearRollout(engine, c, batch[bi], { mirrorY: false, noise }).fitness;
      }
      cands.push({ idx: p, sign, fit: f / batch.length - 0.002 * l2, vec: v });
    }
  }
  cands.sort((a, b) => b.fit - a.fit);
  const fMean = cands.reduce((a, c) => a + c.fit, 0) / POP;
  const fStd = Math.sqrt(cands.reduce((a, c) => a + (c.fit - fMean) ** 2, 0) / POP) + 1e-6;
  const grad = new Float64Array(D);
  for (let r = 0; r < POP; r++) {
    const u = 0.55 * uCentered[r] + 0.45 * ((cands[r].fit - fMean) / fStd) / POP;
    const eps = epsList[cands[r].idx];
    const sgn = cands[r].sign;
    for (let d = 0; d < D; d++) grad[d] += u * sgn * eps[d];
  }
  const lr = 0.022 * Math.pow(0.95, gen);
  for (let d = 0; d < D; d++) {
    mAdam[d] = 0.85 * mAdam[d] + 0.15 * grad[d];
    vAdam[d] = 0.99 * vAdam[d] + 0.01 * grad[d] * grad[d];
    const mh = mAdam[d] / (1 - Math.pow(0.85, gen));
    const vh = vAdam[d] / (1 - Math.pow(0.99, gen));
    mean[d] += (lr * mh) / (Math.sqrt(vh) + 1e-8);
  }
  sigma = Math.max(0.022, sigma * 0.95);
  if (gen % 4 === 0 || gen === MAX_GENS) {
    const vm = evalVal(mean);
    const vb = evalVal(cands[0].vec);
    const best = (vb.ok > vm.ok || (vb.ok === vm.ok && vb.fit > vm.fit)) ? { vec: cands[0].vec, ...vb } : { vec: mean, ...vm };
    if (best.ok > eliteValOk || (best.ok === eliteValOk && best.fit > eliteValFit)) {
      eliteValOk = best.ok; eliteValFit = best.fit; eliteVec = Float64Array.from(best.vec);
    }
    for (let d = 0; d < D; d++) mean[d] = 0.85 * mean[d] + 0.15 * eliteVec[d];
    console.log(`[Dedicated Bin-C Gene Generalization Polish] Gen ${gen}: val=${best.ok}/${valSeeds.length} fit=${best.fit.toFixed(1)} | elite=${eliteValOk}/${valSeeds.length} (fit=${eliteValFit.toFixed(1)})`);
  }
}

const clearGenome = unpack(nomBinGenome, eliteVec);
clearGenome.genomeId = 'dna-clear-red-binC-21dof-5finger';
clearGenome.description = 'Dedicated 728-active-param (912 B W8A32) Digital DNA skill gene for clearing obstructing Red spheres from Bin A to Auxiliary Bin C.';
fs.writeFileSync(path.join(ROOT, 'presets', 'dna_clear_red_binC.json'), JSON.stringify(clearGenome, null, 2));

const clearCore = new DnaCore(clearGenome);
let dedOk = 0;
for (let s = 9101; s <= 9120; s++) {
  if (evalClearRollout(engine, clearCore, s, { mirrorY: false }).success) dedOk++;
}
console.log(`[Dedicated 912 B Clear-Red-to-Bin-C Gene (20 unseen seeds)] Success: ${dedOk}/20 (${dedOk*5}%)`);
fs.writeFileSync(path.join(OUT_DIR, 'binC_gene_comparison.json'), JSON.stringify({
  unseen_20_raw_single_912B: `${rawOk}/20 (${rawOk*5}%)`,
  unseen_20_mirrored_single_912B: `${mirOk}/20 (${mirOk*5}%)`,
  unseen_20_dedicated_2nd_912B: `${dedOk}/20 (${dedOk*5}%)`
}, null, 2));
process.exit(0);
