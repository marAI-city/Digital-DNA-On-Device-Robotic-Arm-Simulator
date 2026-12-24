/**
 * Collects 250 successful closed-loop Red->Bin C clearing demonstrations from the trained 912 B
 * `dna_clear_red_binC.json` gene (with slight visual noise augmentation) so Heavy MLP-256,
 * Heavy LSTM-128, and ACT Transformer can also learn a dedicated converged Bin-C clearing skill
 * for a 100% fair Regime 2 decluttering comparison.
 */
import fs from 'node:fs';
import path from 'node:path';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { buildScenarioMjcf } from '../src/physics/mjcfBuilder';
import { encodeBinSortingObs, decodeBinSortingMotorReadout, setPerceptionNoiseSeed } from '../src/models/digitalDnaAgent';
import { DEFAULT_DISTURBANCE } from '../src/scenarios/baseScenario';
import { SeededRNG } from '../src/utils/prng';
import type { AgentObservation, DigitalDnaGenome } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const DEMO_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'heavy_pareto', 'demos');
fs.mkdirSync(DEMO_DIR, { recursive: true });

const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const isIn = (p: [number, number, number], c: [number, number, number], h: number) =>
  Math.abs(p[0] - c[0]) <= h && Math.abs(p[1] - c[1]) <= h && p[2] >= c[2] + 0.01 && p[2] <= c[2] + 0.13;

const engine = new MujocoEngine();
await engine.init();
engine.includeRedTactile = true;

const g: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_clear_red_binC.json'), 'utf-8'));
const w = g.weights;
const cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];

const obsChunks: Float32Array[] = [];
const actChunks: Float32Array[] = [];
const epLens: number[] = [];
const TARGET_DEMOS = 250;
let attempts = 0;

for (let seed = 12001; epLens.length < TARGET_DEMOS && seed < 12600; seed++) {
  attempts++;
  const K = 2 + ((seed % 4) * 2); // mix K in {2, 4, 6, 8}
  const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: K, includeAuxBinC: true });
  engine.loadXml(xml, `clear_demo_k${K}.xml`);
  engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0.0, 0.0]);
  engine.setHandQpos([-0.30,-0.44,-0.14,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06]);
  const blueAdr = engine.getJointQposAdr('blue_ball_free');
  const redAdrs = Array.from({ length: K }, (_, i) => engine.getJointQposAdr(`red_ball_${i + 1}_free`));
  const redDofs = Array.from({ length: K }, (_, i) => engine.getJointDofAdr(`red_ball_${i + 1}_free`));

  const rng = new SeededRNG(seed * 733 + 19);
  const pts: [number, number][] = [];
  const sep = K <= 4 ? 0.088 : K <= 6 ? 0.080 : 0.077;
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
  setPerceptionNoiseSeed(seed * 31 + 7);

  const v = new Float64Array(16), h = new Float64Array(8), o = new Float32Array(8), obsB = new Float32Array(18), tB = new Float64Array(6);
  const maxSteps = 1000; // 2.00 s
  const epObs = new Float32Array(maxSteps * 18);
  const epAct = new Float32Array(maxSteps * 8);
  const noise = (seed % 3 === 0) ? { posStdM: 0.005, velStdMs: 0.05 } : undefined;
  const others = [blueAdr, ...redAdrs.slice(1)];
  let maxZ = 0.284, partsMask = 0, contacted = false;

  for (let st = 0; st < maxSteps; st++) {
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
      sloshAngles: [0, 0], sloshAngVels: [0, 0], impactForceN: hc.totalHandForceN, phase: st / maxSteps,
      extra: { redX: nearO[0], redY: nearO[1], redZ: nearO[2], handContactN: hc.totalHandForceN, fingerPartsTouching: hc.activePartsCount }
    };
    const enc = encodeBinSortingObs(obs, obsB, noise);
    for (let i = 0; i < 16; i++) {
      let pre = w.b_soma[i];
      for (let j = 0; j < 18; j++) pre += w.W_phys[i * 18 + j] * obsB[j];
      for (let k = 0; k < 8; k++) pre += w.W_mem[i * 8 + k] * h[k];
      v[i] += (engine.dt / Math.max(engine.dt, w.tau_m[i])) * (-v[i] + Math.tanh(pre));
    }
    for (let k = 0; k < 8; k++) {
      let p = cues[k];
      for (let i = 0; i < 16; i++) p += w.W_elig[k * 16 + i] * v[i];
      h[k] = clamp(h[k] + engine.dt * (-w.alpha_mem[k] * h[k] + w.beta_mem[k] * Math.tanh(p)), -3, 3);
    }
    for (let j = 0; j < 8; j++) {
      let sm = w.b_out[j];
      for (let i = 0; i < 16; i++) sm += w.W_out[j * 16 + i] * v[i];
      o[j] = Math.tanh(sm);
    }
    epObs.set(obsB, st * 18);
    epAct.set(o, st * 8);
    const act = decodeBinSortingMotorReadout(obs, o, GAINS, tB, enc);
    engine.clearExternalForces();
    engine.setArmTorques(act.torques);
    engine.setHandTorques(act.handTorques);
    engine.step();
    if (hc.totalHandForceN > 0.2 && hc.activePartsCount >= 2) { contacted = true; partsMask |= hc.activePartsMask; }
    if (d.qpos[redAdrs[0] + 2] > maxZ) maxZ = d.qpos[redAdrs[0] + 2];
  }
  const d = engine.data!;
  const rEnd: [number, number, number] = [d.qpos[redAdrs[0]], d.qpos[redAdrs[0] + 1], d.qpos[redAdrs[0] + 2]];
  const bEnd: [number, number, number] = [d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]];
  let parts = 0; for (let b = 0; b < 6; b++) if ((partsMask & (1 << b)) !== 0) parts++;
  if (contacted && parts >= 3 && maxZ >= 0.37 && isIn(rEnd, BIN_C, 0.130) && isIn(bEnd, BIN_A, 0.145)) {
    obsChunks.push(epObs);
    actChunks.push(epAct);
    epLens.push(maxSteps);
  }
}

const totalSteps = epLens.reduce((a, b) => a + b, 0);
const flatObs = new Float32Array(totalSteps * 18);
const flatAct = new Float32Array(totalSteps * 8);
let off = 0;
for (let i = 0; i < epLens.length; i++) {
  flatObs.set(obsChunks[i], off * 18);
  flatAct.set(actChunks[i], off * 8);
  off += epLens[i];
}
fs.writeFileSync(path.join(DEMO_DIR, 'clear_red_obs.f32'), Buffer.from(flatObs.buffer));
fs.writeFileSync(path.join(DEMO_DIR, 'clear_red_act.f32'), Buffer.from(flatAct.buffer));
fs.writeFileSync(path.join(DEMO_DIR, 'clear_red_lens.i32'), Buffer.from(new Int32Array(epLens).buffer));
console.log(`[Clear-Red Demos Collected] ${epLens.length}/${attempts} successful episodes, total steps = ${totalSteps}`);
process.exit(0);
