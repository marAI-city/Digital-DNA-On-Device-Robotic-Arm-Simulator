/**
 * Task 8 Priority 3(A): Collect Disjoint Demonstrations from V_val-Selected Single-tau Teacher
 *
 * Uses the EXACT SAME disjoint demo seed partitions as bench_collect_demos.ts:
 *   - Task 1 (baseball):    seeds 31001..31750 (400 nominal/DR + 350 multi-tier speeds/noise)
 *   - Task 2 (bin_sorting): seeds 32001..32550 (550 sorting episodes, 1/3 with 12 mm vision noise)
 * Automatically picks the V_val-best Single-tau checkpoint across all frozen seeds (101..1010)
 * strictly by (bestVal40, bestValScore) — ZERO test-set peeking!
 *
 * Saves binary buffers to presets/training_checkpoints/matched_stage2/single_tau_demos/
 * (non-destructive; never touches benchmark_suite/heavy_demos/).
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
import type { DigitalDnaGenome } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const S2_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'matched_stage2');
const CKPT_DIR = path.join(S2_DIR, 'checkpoints');
const DEMO_DIR = path.join(S2_DIR, 'single_tau_demos');
fs.mkdirSync(DEMO_DIR, { recursive: true });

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

function selectValBestSingleTau(task: 'baseball' | 'bin_sorting') {
  const seeds = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010];
  let best: any = null;
  for (const s of seeds) {
    const fp = path.join(CKPT_DIR, `s2_${task}_single_tau_s${s}.json`);
    if (!fs.existsSync(fp)) continue;
    const c = JSON.parse(fs.readFileSync(fp, 'utf-8'));
    if (!best || c.bestVal40 > best.bestVal40 || (c.bestVal40 === best.bestVal40 && c.bestValScore > best.bestValScore)) {
      best = c;
    }
  }
  if (!best) throw new Error(`No single_tau checkpoints found for ${task}`);
  return best;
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
  console.log(`[SAVED Single-tau ${name}] ${lens.length} episodes, ${totalSteps} steps`);
}

async function main() {
  const engine = new MujocoEngine();
  await engine.init();
  const bSc = new BaseballCatchScenario();
  const binSc = new BinPickAndPlaceScenario();

  const stT1 = selectValBestSingleTau('baseball');
  const stT2 = selectValBestSingleTau('bin_sorting');
  console.log(`[TEACHERS] Single-tau T1=s${stT1.trainSeed} (V_val=${stT1.bestVal40}/40, score=${stT1.bestValScore}) | T2=s${stT2.trainSeed} (V_val=${stT2.bestVal40}/40, score=${stT2.bestValScore})`);

  const meta: any = {
    generatedAt: new Date().toISOString(),
    teachers: {
      baseball: { trainSeed: stT1.trainSeed, val40: stT1.bestVal40, valScore: stT1.bestValScore },
      bin_sorting: { trainSeed: stT2.trainSeed, val40: stT2.bestVal40, valScore: stT2.bestValScore },
    }
  };

  // 1. Task 1 Baseball (seeds 31001..31750)
  {
    const core = new DnaCore(stT1.genome);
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
    meta.baseball = { attempted: 750, savedEpisodes: lens.length, totalSteps: lens.reduce((a, b) => a + b, 0) };
  }

  // 2. Task 2 Bin Sorting (seeds 32001..32550)
  {
    const core = new DnaCore(stT2.genome);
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
    meta.bin_sorting = { attempted: 550, savedEpisodes: lens.length, totalSteps: lens.reduce((a, b) => a + b, 0) };
  }

  fs.writeFileSync(path.join(S2_DIR, 'task8_single_tau_demo_meta.json'), JSON.stringify(meta, null, 2));
  process.exit(0);
}

main().catch((e) => { console.error(e); process.exit(1); });
