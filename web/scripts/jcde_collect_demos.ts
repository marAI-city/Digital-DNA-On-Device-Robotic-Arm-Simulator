/**
 * Collects 400 diverse domain-randomized 500 Hz expert trajectories per task (seeds 1000..1399,
 * strictly disjoint from unseen test suites 5001..5100 and 8001..8100) for training Converged
 * Heavy Baselines (MLP-256, LSTM-128, ACT Transformer, 1D-UNet Diffusion Policy) on RTX 3090.
 *
 * Exports compact binary Float32 files (obs: [N, 18], act: [N, 8], ep_lens: int32[]) into
 * presets/training_checkpoints/heavy_pareto/demos/.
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
import type { DigitalDnaGenome, DisturbanceParams } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const OUT_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'heavy_pareto', 'demos');
fs.mkdirSync(OUT_DIR, { recursive: true });

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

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

async function collectTask(engine: MujocoEngine, task: 'baseball' | 'bin_sorting', targetEps: number) {
  const g: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', `dna_${task}.json`), 'utf-8'));
  const core = new DnaCore(g);
  const sc = task === 'baseball' ? new BaseballCatchScenario() : new BinPickAndPlaceScenario();
  const gains = { kpTask: 440, kdTask: 48, kdJoint: 14 };
  const obsBuf = new Float32Array(18);
  const torqueBuf = new Float64Array(6);

  const allObs: number[] = [];
  const allAct: number[] = [];
  const epLens: number[] = [];
  let kept = 0;
  let tried = 0;

  for (let i = 0; i < targetEps + 120 && kept < targetEps; i++) {
    tried++;
    const seed = (task === 'baseball' ? 1000 : 2000) + i;
    const spin = task === 'baseball' ? (((i * 37) % 21) - 10) * 0.11 : 0;
    const usePrior = task === 'baseball' && (i % 4 !== 0); // 25% blind zero-prior demos!
    const spinEst = usePrior ? spin * 0.95 : 0;
    // Mix nominal (50%) + light/moderate vision noise (50%) for strong BC/ACT/Diffusion generalization
    const noiseLevel = i % 2 === 0 ? 0 : (i % 4 === 1 ? 0.006 : 0.012);
    const noise: PerceptionNoiseConfig = { posStdM: noiseLevel, velStdMs: noiseLevel * 10 };

    const dist: DisturbanceParams = { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 };
    setPerceptionNoiseSeed(seed * 31 + 13);
    sc.reset(engine, seed, dist, usePrior ? 2 : 1);
    core.reset();

    const epObs: number[] = [];
    const epAct: number[] = [];
    const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
    for (let s = 0; s < maxSteps; s++) {
      const obs = sc.getObservation(engine);
      let action;
      if (task === 'baseball') {
        const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf, noise);
        const o = core.step(obsBuf, engine.dt);
        for (let k = 0; k < 18; k++) epObs.push(obsBuf[k]);
        for (let k = 0; k < 8; k++) epAct.push(o[k]);
        action = decodeBaseballMotorReadout(obs, o, gains, spinEst, torqueBuf, { projY: enc.projY, projZ: enc.projZ });
      } else {
        const enc = encodeBinSortingObs(obs, obsBuf, noise);
        const o = core.step(obsBuf, engine.dt);
        for (let k = 0; k < 18; k++) epObs.push(obsBuf[k]);
        for (let k = 0; k < 8; k++) epAct.push(o[k]);
        action = decodeBinSortingMotorReadout(obs, o, gains, torqueBuf, enc);
      }
      sc.beforeStep(engine, action);
      engine.step();
      sc.afterStep(engine, action);
      if (sc.isDone(engine)) break;
    }
    const ev = sc.evaluateTrial(engine);
    if (ev.success) {
      for (let k = 0; k < epObs.length; k++) allObs.push(epObs[k]);
      for (let k = 0; k < epAct.length; k++) allAct.push(epAct[k]);
      epLens.push(epAct.length / 8);
      kept++;
    }
  }

  const obsF32 = Float32Array.from(allObs);
  const actF32 = Float32Array.from(allAct);
  const lenI32 = Int32Array.from(epLens);
  fs.writeFileSync(path.join(OUT_DIR, `${task}_obs.f32`), Buffer.from(obsF32.buffer));
  fs.writeFileSync(path.join(OUT_DIR, `${task}_act.f32`), Buffer.from(actF32.buffer));
  fs.writeFileSync(path.join(OUT_DIR, `${task}_lens.i32`), Buffer.from(lenI32.buffer));
  console.log(`[Demos Collected] ${task}: ${kept}/${tried} successful episodes, total steps = ${actF32.length / 8}`);
}

const engine = new MujocoEngine();
await engine.init();
await collectTask(engine, 'baseball', 400);
await collectTask(engine, 'bin_sorting', 400);
process.exit(0);
