/**
 * JCDE Digital DNA Benchmark Suite — P1-2: Classical FSM Failure Diagnosis & V_val-Only Threshold Tuning
 *
 * Strictly enforces:
 *   1. Diagnoses exact failure stages of original untuned Task 1 & Task 2 FSM on V_val (41001..41020 / 42001..42020).
 *   2. Tunes FSM parameters STRICTLY on V_val (explicit search space & budget logged: 60 configs x 20 val seeds = 1,200 rollouts/task).
 *   3. Evaluates BOTH untuned and V_val-tuned FSM on strictly untouched Fresh Test Sets (50001..50100 / 60001..60100, Nominal & Severe DR).
 *   4. Saves complete JSON report to presets/training_checkpoints/benchmark_suite/p1_2_fsm_diagnosis_and_tuning.json.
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
import type { DisturbanceParams } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const REV_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'benchmark_suite');
fs.mkdirSync(REV_DIR, { recursive: true });
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };

let GIT_HASH = 'unknown';
try { GIT_HASH = execSync('git rev-parse --short HEAD', { cwd: ROOT, encoding: 'utf-8' }).trim(); } catch {}

const VAL_T1 = Array.from({ length: 20 }, (_, i) => 41001 + i);
const VAL_T2 = Array.from({ length: 20 }, (_, i) => 42001 + i);
const TEST_T1 = Array.from({ length: 100 }, (_, i) => 50001 + i);
const TEST_T2 = Array.from({ length: 100 }, (_, i) => 60001 + i);

function wilsonCI(k: number, n: number): [number, number] {
  const z = 1.959963984540054, p = k / n, d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Number((Math.max(0, c - h) * 100).toFixed(1)), Number((Math.min(1, c + h) * 100).toFixed(1))];
}

// ============================================================================
// Parameterized Task 1 FSM
// ============================================================================
interface T1FsmParams {
  loomThresh: number;
  ttiThresh: number;
  proxThresh: number;
  prePitch: number;
  preClosure: number;
  grabClosure: number;
  postCushionX: number;
  postVelX: number;
}
const T1_UNTUNED: T1FsmParams = {
  loomThresh: 0.22, ttiThresh: 0.085, proxThresh: 0.28,
  prePitch: -0.35, preClosure: -0.88, grabClosure: 1.0,
  postCushionX: -0.22, postVelX: -0.45
};

function evalT1Fsm(engine: MujocoEngine, sc: BaseballCatchScenario, p: T1FsmParams, seeds: number[], severeDR = false) {
  const obsBuf = new Float32Array(18), out = new Float32Array(8), tBuf = new Float64Array(6);
  let ok = 0, eSum = 0;
  let diag = { openFail: 0, noContact: 0, pocketFail: 0, oppFail: 0, rollDrop: 0, floorDrop: 0, preClosSum: 0 };
  const passVec: number[] = [];

  for (const seed of seeds) {
    const rng = new SeededRNG(seed * 193 + 11);
    const spin = Number(rng.range(-1.0, 1.1).toFixed(3));
    const usePrior = seed % 10 !== 1 && seed % 10 !== 6;
    const spinEst = usePrior ? spin * 0.95 : 0;
    const dist: DisturbanceParams = { ...DEFAULT_DISTURBANCE, spinAccelY: spin, windDrag: 0.04, ballRestitution: 0.85 };
    setPerceptionNoiseSeed(seed * 31 + 7);
    sc.reset(engine, seed, dist, usePrior ? 2 : 1);

    const bodyId = engine.getBodyId('baseball');
    const origMass = engine.model!.body_mass[bodyId];
    const origIn = [engine.model!.body_inertia[bodyId * 3], engine.model!.body_inertia[bodyId * 3 + 1], engine.model!.body_inertia[bodyId * 3 + 2]];
    const origFric = Float64Array.from(engine.model!.geom_friction);
    if (severeDR) {
      const sq = Float64Array.from(engine.data!.qpos), sv = Float64Array.from(engine.data!.qvel);
      engine.model!.body_mass[bodyId] = origMass * 1.40;
      for (let k = 0; k < 3; k++) engine.model!.body_inertia[bodyId * 3 + k] = origIn[k] * 1.40;
      engine.mj.mj_setConst(engine.model!, engine.data!);
      engine.data!.qpos.set(sq); engine.data!.qvel.set(sv);
      for (let gi = 0; gi < engine.model!.ngeom * 3; gi++) engine.model!.geom_friction[gi] = origFric[gi] * 0.65;
      engine.forward();
    }

    const noise: PerceptionNoiseConfig | undefined = severeDR ? { posStdM: 0.015, velStdMs: 0.15 } : undefined;
    const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
    let latched = false;
    for (let s = 0; s < maxSteps; s++) {
      const obs = sc.getObservation(engine);
      const enc = encodeBaseballSpatioPhysicalObs(obs, spinEst, obsBuf, noise);
      const contacted = (obs.extra.contactDetected ?? 0) > 0.5;
      const loom = obsBuf[10], prox = obsBuf[11];
      if (contacted) latched = true;
      const shouldGrab = latched || contacted || loom > p.loomThresh || (enc.tti < p.ttiThresh && prox > p.proxThresh);
      out[0] = (contacted || latched) ? p.postCushionX : 0.05;
      out[1] = 0.0;
      out[2] = (contacted || latched) ? 0.05 : -0.02;
      out[3] = (contacted || latched) ? p.postVelX : 0.0;
      out[4] = p.prePitch;
      out[5] = shouldGrab ? p.grabClosure : p.preClosure;
      out[6] = shouldGrab ? 0.48 : -0.25;
      out[7] = shouldGrab ? 0.72 : -0.20;
      const act = decodeBaseballMotorReadout(obs, out, GAINS, spinEst, tBuf, { projY: enc.projY, projZ: enc.projZ });
      if (severeDR) {
        for (let i = 0; i < 6; i++) act.torques[i] = obs.qfrcBias[i] + (act.torques[i] - obs.qfrcBias[i]) * 0.85;
        for (let i = 0; i < 15; i++) act.handTorques[i] = obs.handQfrcBias[i] + (act.handTorques[i] - obs.handQfrcBias[i]) * 0.85;
      }
      sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
      if (sc.isDone(engine)) break;
    }

    const ev = sc.evaluateTrial(engine);
    const d = ev.discrepancy;
    if (ev.success) ok++;
    passVec.push(ev.success ? 1 : 0);
    eSum += engine.metrics.mechanicalEnergyJ;
    diag.preClosSum += d.closureAtArrival ?? 0;
    if (!ev.success) {
      if ((d.closureAtArrival ?? 0) >= 0.32) diag.openFail++;
      if ((d.fingerPartsContacted ?? 0) === 0) diag.noContact++;
      if (d.ballDropped) diag.floorDrop++;
      if (!d.opposingContact) diag.oppFail++;
      if (!d.wristRollSurvived) diag.rollDrop++;
      if ((d.endLocalDistCm ?? 99) >= 5.0) diag.pocketFail++;
    }

    if (severeDR) {
      engine.model!.body_mass[bodyId] = origMass;
      for (let k = 0; k < 3; k++) engine.model!.body_inertia[bodyId * 3 + k] = origIn[k];
      engine.mj.mj_setConst(engine.model!, engine.data!);
      engine.model!.geom_friction.set(origFric);
    }
  }
  return {
    ok, n: seeds.length,
    pct: Number(((ok / seeds.length) * 100).toFixed(1)),
    ci: wilsonCI(ok, seeds.length),
    meanE: Number((eSum / seeds.length).toFixed(2)),
    meanPreClosure: Number((diag.preClosSum / seeds.length).toFixed(3)),
    failureBreakdown: diag,
    passVec
  };
}

// ============================================================================
// Parameterized Task 2 FSM
// ============================================================================
interface T2FsmParams {
  pocketThresh: number;
  grabStepsMin: number;
  liftZThresh: number;
  transportRatePerStep: number; // smooth ramp of alpha from -1 to +1 (0 = instantaneous jump as in untuned FSM)
  releaseHorizThresh: number;
  releaseZOffset: number;
  releaseClosure: number;
  liftZOffset: number;
}
const T2_UNTUNED: T2FsmParams = {
  pocketThresh: 0.58, grabStepsMin: 55, liftZThresh: 0.445,
  transportRatePerStep: 0.0, // instantaneous jump -1 -> +1
  releaseHorizThresh: 0.62, releaseZOffset: -0.05, releaseClosure: -0.92, liftZOffset: 0.72
};

function evalT2Fsm(engine: MujocoEngine, sc: BinPickAndPlaceScenario, p: T2FsmParams, seeds: number[], severeDR = false) {
  const obsBuf = new Float32Array(18), out = new Float32Array(8), tBuf = new Float64Array(6);
  let ok = 0, eSum = 0;
  const diag = {
    picked: 0, lifted: 0, reachedLift: 0, reachedTransport: 0, reachedRelease: 0,
    blueInB: 0, redDisturbed: 0, dropped: 0, stuckInHandAtEnd: 0
  };
  const passVec: number[] = [];

  for (const seed of seeds) {
    setPerceptionNoiseSeed(seed * 31 + 7);
    sc.setConfig({ numRedBalls: 2, declutterMode: 'single_shot' });
    sc.reset(engine, seed, { ...DEFAULT_DISTURBANCE }, 1);

    const bodyId = engine.getBodyId('blue_ball');
    const origMass = engine.model!.body_mass[bodyId];
    const origIn = [engine.model!.body_inertia[bodyId * 3], engine.model!.body_inertia[bodyId * 3 + 1], engine.model!.body_inertia[bodyId * 3 + 2]];
    const origFric = Float64Array.from(engine.model!.geom_friction);
    if (severeDR) {
      const sq = Float64Array.from(engine.data!.qpos), sv = Float64Array.from(engine.data!.qvel);
      engine.model!.body_mass[bodyId] = origMass * 1.40;
      for (let k = 0; k < 3; k++) engine.model!.body_inertia[bodyId * 3 + k] = origIn[k] * 1.40;
      engine.mj.mj_setConst(engine.model!, engine.data!);
      engine.data!.qpos.set(sq); engine.data!.qvel.set(sv);
      for (let gi = 0; gi < engine.model!.ngeom * 3; gi++) engine.model!.geom_friction[gi] = origFric[gi] * 0.65;
      engine.forward();
    }

    const noise: PerceptionNoiseConfig | undefined = severeDR ? { posStdM: 0.015, velStdMs: 0.15 } : undefined;
    const maxSteps = Math.ceil(sc.maxDurationS / engine.dt) + 2;
    let st: 'approach' | 'grab' | 'lift' | 'transport' | 'release' = 'approach';
    let grabSteps = 0, alphaCmd = -1.0;
    let hitLift = false, hitTrans = false, hitRel = false;

    for (let s = 0; s < maxSteps; s++) {
      const obs = sc.getObservation(engine);
      const enc = encodeBinSortingObs(obs, obsBuf, noise);
      const horizB = obsBuf[9], pocketB = obsBuf[10], horizT = obsBuf[11], partsNorm = obsBuf[13], lifted = obsBuf[17] > 0.5;
      const eeZ = obs.eePos[2];

      if (st === 'approach') {
        if (pocketB > p.pocketThresh) { st = 'grab'; grabSteps = 0; }
      } else if (st === 'grab') {
        grabSteps++;
        if (grabSteps > p.grabStepsMin && partsNorm >= 0.33) { st = 'lift'; hitLift = true; }
        else if (grabSteps > 140 && partsNorm < 0.17) { st = 'approach'; }
      } else if (st === 'lift') {
        if (lifted || eeZ > p.liftZThresh) { st = 'transport'; hitTrans = true; }
      } else if (st === 'transport') {
        if (horizT > p.releaseHorizThresh) { st = 'release'; hitRel = true; }
      }

      if (st === 'approach') {
        alphaCmd = -1.0;
        out.set([0, 0, horizB > 0.55 ? -0.35 : 0.38, -1.0, 0, -0.88, -0.25, -0.20]);
      } else if (st === 'grab') {
        alphaCmd = -1.0;
        out.set([0, 0, -0.38, -1.0, 0, 0.94, 0.40, 0.65]);
      } else if (st === 'lift') {
        alphaCmd = -1.0;
        out.set([0, 0, p.liftZOffset, -1.0, 0, 0.96, 0.45, 0.70]);
      } else if (st === 'transport') {
        alphaCmd = p.transportRatePerStep > 0 ? Math.min(1.0, alphaCmd + p.transportRatePerStep) : 1.0;
        out.set([0, 0, 0.55, alphaCmd, 0, 0.96, 0.45, 0.70]);
      } else {
        alphaCmd = 1.0;
        out.set([0, 0, p.releaseZOffset, 1.0, 0, p.releaseClosure, -0.35, -0.25]);
      }

      const act = decodeBinSortingMotorReadout(obs, out, GAINS, tBuf, enc);
      if (severeDR) {
        for (let i = 0; i < 6; i++) act.torques[i] = obs.qfrcBias[i] + (act.torques[i] - obs.qfrcBias[i]) * 0.85;
        for (let i = 0; i < 15; i++) act.handTorques[i] = obs.handQfrcBias[i] + (act.handTorques[i] - obs.handQfrcBias[i]) * 0.85;
      }
      sc.beforeStep(engine, act); engine.step(); sc.afterStep(engine, act);
      if (sc.isDone(engine)) break;
    }

    const ev = sc.evaluateTrial(engine);
    const d = ev.discrepancy;
    const blueAdr = engine.getJointQposAdr('blue_ball_free');
    const bz = engine.data!.qpos[blueAdr + 2];
    if (ev.success) ok++;
    passVec.push(ev.success ? 1 : 0);
    eSum += engine.metrics.mechanicalEnergyJ;
    if (d.blueBallPicked) diag.picked++;
    if (d.blueBallLifted) diag.lifted++;
    if (hitLift) diag.reachedLift++;
    if (hitTrans) diag.reachedTransport++;
    if (hitRel) diag.reachedRelease++;
    if ((d.blueToTargetBinCm ?? 99) <= 14.2 && bz >= 0.25 && bz <= 0.38) diag.blueInB++;
    if (d.redDistractorDisturbed) diag.redDisturbed++;
    if (d.ballDropped) diag.dropped++;
    if (bz > 0.38) diag.stuckInHandAtEnd++;

    if (severeDR) {
      engine.model!.body_mass[bodyId] = origMass;
      for (let k = 0; k < 3; k++) engine.model!.body_inertia[bodyId * 3 + k] = origIn[k];
      engine.mj.mj_setConst(engine.model!, engine.data!);
      engine.model!.geom_friction.set(origFric);
    }
  }
  return {
    ok, n: seeds.length,
    pct: Number(((ok / seeds.length) * 100).toFixed(1)),
    ci: wilsonCI(ok, seeds.length),
    meanE: Number((eSum / seeds.length).toFixed(2)),
    stageDiagnostics: diag,
    passVec
  };
}

async function main() {
  const engine = new MujocoEngine();
  await engine.init();
  const bSc = new BaseballCatchScenario();
  const binSc = new BinPickAndPlaceScenario();

  console.log('=== P1-2: DIAGNOSING UNTUNED FSM ON V_VAL (20 SEEDS) ===');
  const t1UntunedVal = evalT1Fsm(engine, bSc, T1_UNTUNED, VAL_T1, false);
  const t2UntunedVal = evalT2Fsm(engine, binSc, T2_UNTUNED, VAL_T2, false);
  console.log('T1 Untuned FSM Val:', t1UntunedVal.pct + '%', t1UntunedVal.failureBreakdown, 'meanPreClos=', t1UntunedVal.meanPreClosure);
  console.log('T2 Untuned FSM Val:', t2UntunedVal.pct + '%', t2UntunedVal.stageDiagnostics);

  // Tune Task 1 FSM strictly on V_val (60 structured grid/random candidates x 20 val seeds = 1,200 rollouts)
  console.log('\n=== TUNING TASK 1 FSM STRICTLY ON V_VAL (60 candidates = 1,200 rollouts) ===');
  const t1SearchGrid: T1FsmParams[] = [];
  for (const loomThresh of [0.55, 0.72, 0.85, 0.94, 0.99]) {
    for (const ttiThresh of [0.025, 0.045, 0.065]) {
      for (const prePitch of [-0.35, -0.15, 0.05, 0.25]) {
        t1SearchGrid.push({
          loomThresh, ttiThresh, proxThresh: 0.45,
          prePitch, preClosure: -0.92, grabClosure: 1.0,
          postCushionX: -0.25, postVelX: -0.45
        });
      }
    }
  }
  let bestT1Params = T1_UNTUNED, bestT1Val = t1UntunedVal;
  for (const cand of t1SearchGrid) {
    const r = evalT1Fsm(engine, bSc, cand, VAL_T1, false);
    if (r.ok > bestT1Val.ok || (r.ok === bestT1Val.ok && r.meanE < bestT1Val.meanE)) {
      bestT1Val = r; bestT1Params = cand;
    }
  }
  console.log(`T1 Tuned FSM best V_val: ${bestT1Val.pct}% (${bestT1Val.ok}/20, E=${bestT1Val.meanE}J) params=`, bestT1Params);

  // Tune Task 2 FSM strictly on V_val (64 structured grid candidates x 20 val seeds = 1,280 rollouts)
  console.log('\n=== TUNING TASK 2 FSM STRICTLY ON V_VAL (64 candidates = 1,280 rollouts) ===');
  const t2SearchGrid: T2FsmParams[] = [];
  for (const transportRatePerStep of [0.0, 0.008, 0.015, 0.030]) {
    for (const releaseZOffset of [-0.45, -0.20, 0.15, 0.45]) {
      for (const releaseHorizThresh of [0.55, 0.72]) {
        for (const grabStepsMin of [35, 65]) {
          t2SearchGrid.push({
            pocketThresh: 0.58, grabStepsMin, liftZThresh: 0.455,
            transportRatePerStep, releaseHorizThresh, releaseZOffset,
            releaseClosure: -0.98, liftZOffset: 0.78
          });
        }
      }
    }
  }
  let bestT2Params = T2_UNTUNED, bestT2Val = t2UntunedVal;
  for (const cand of t2SearchGrid) {
    const r = evalT2Fsm(engine, binSc, cand, VAL_T2, false);
    if (r.ok > bestT2Val.ok || (r.ok === bestT2Val.ok && r.meanE < bestT2Val.meanE)) {
      bestT2Val = r; bestT2Params = cand;
    }
  }
  console.log(`T2 Tuned FSM best V_val: ${bestT2Val.pct}% (${bestT2Val.ok}/20, E=${bestT2Val.meanE}J) params=`, bestT2Params);

  // Evaluate Untuned vs V_val-Tuned FSM on strictly untouched Fresh Test Sets (n=100, Nominal & Severe DR)
  console.log('\n=== EVALUATING UNTUNED & V_VAL-TUNED FSM ON FRESH TEST SETS (n=100) ===');
  const report = {
    gitCommit: GIT_HASH,
    generatedAt: new Date().toISOString(),
    tuningBudget: {
      task1Candidates: t1SearchGrid.length, task1ValRollouts: t1SearchGrid.length * VAL_T1.length,
      task2Candidates: t2SearchGrid.length, task2ValRollouts: t2SearchGrid.length * VAL_T2.length
    },
    task1: {
      untunedParams: T1_UNTUNED,
      tunedParams: bestT1Params,
      untunedVal: t1UntunedVal,
      tunedVal: bestT1Val,
      untunedTestNom: evalT1Fsm(engine, bSc, T1_UNTUNED, TEST_T1, false),
      untunedTestDr: evalT1Fsm(engine, bSc, T1_UNTUNED, TEST_T1, true),
      tunedTestNom: evalT1Fsm(engine, bSc, bestT1Params, TEST_T1, false),
      tunedTestDr: evalT1Fsm(engine, bSc, bestT1Params, TEST_T1, true)
    },
    task2: {
      untunedParams: T2_UNTUNED,
      tunedParams: bestT2Params,
      untunedVal: t2UntunedVal,
      tunedVal: bestT2Val,
      untunedTestNom: evalT2Fsm(engine, binSc, T2_UNTUNED, TEST_T2, false),
      untunedTestDr: evalT2Fsm(engine, binSc, T2_UNTUNED, TEST_T2, true),
      tunedTestNom: evalT2Fsm(engine, binSc, bestT2Params, TEST_T2, false),
      tunedTestDr: evalT2Fsm(engine, binSc, bestT2Params, TEST_T2, true)
    }
  };

  const outPath = path.join(REV_DIR, 'p1_2_fsm_diagnosis_and_tuning.json');
  fs.writeFileSync(outPath, JSON.stringify(report, null, 2));
  console.log(`[SAVED] ${outPath}`);
  console.log(`T1 Untuned Test(n=100): Nom=${report.task1.untunedTestNom.pct}% DR=${report.task1.untunedTestDr.pct}%`);
  console.log(`T1 Tuned   Test(n=100): Nom=${report.task1.tunedTestNom.pct}% DR=${report.task1.tunedTestDr.pct}%`);
  console.log(`T2 Untuned Test(n=100): Nom=${report.task2.untunedTestNom.pct}% DR=${report.task2.untunedTestDr.pct}% | diag=`, report.task2.untunedTestNom.stageDiagnostics);
  console.log(`T2 Tuned   Test(n=100): Nom=${report.task2.tunedTestNom.pct}% DR=${report.task2.tunedTestDr.pct}% | diag=`, report.task2.tunedTestNom.stageDiagnostics);
  process.exit(0);
}

main().catch((e) => { console.error(e); process.exit(1); });
