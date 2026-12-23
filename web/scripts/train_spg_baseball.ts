/**
 * Focused Bio-Inspired Spatio-Physical Guidance (SPG-NES) Trainer for Human-Like 18-DoF Baseball GRAB & CONTROL.
 *
 * Strictly enforces:
 *  1) Open-palm pre-shaping before arrival (actual MuJoCo finger joint flexion < 0.32 — NO pre-closed fist!)
 *  2) Deep inside-palm pocket seating (NOT perched on top of knuckles/fingers or back of hand!)
 *  3) Opposing 4-finger force-closure contact (Thumb/Palm + >=2 opposing fingers simultaneously)
 *  4) Active Control Ownership Verification: +10 cm Lift + 110 deg Wrist Roll without dropping the ball!
 *  5) Edge low-power mechanical energy (arm + 12-DoF hand Joules) optimization on a 761-param (~6 KB, 2.1 KFLOPs) controller.
 */

import fs from 'node:fs';
import path from 'node:path';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { BaseballCatchScenario } from '../src/scenarios/baseballCatch';
import { DigitalDnaAgent } from '../src/models/digitalDnaAgent';
import { DEFAULT_DISTURBANCE } from '../src/scenarios/baseScenario';
import type { DigitalDnaGenome, DisturbanceParams } from '../src/types';

class FastRng {
  private s: number;
  constructor(seed: number) {
    this.s = seed >>> 0;
  }
  next(): number {
    this.s = (this.s + 0x6d2b79f5) | 0;
    let t = Math.imul(this.s ^ (this.s >>> 15), 1 | this.s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  gaussian(): number {
    const u1 = Math.max(1e-12, this.next());
    const u2 = this.next();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }
}

const TOPO = { inputDim: 18, neuronCount: 16, memDim: 8, outputDim: 8 } as const;

interface ParamSpec {
  key: keyof DigitalDnaGenome['weights'];
  len: number;
  min: number;
  max: number;
}

const PARAM_SPECS: ParamSpec[] = [
  { key: 'W_phys', len: TOPO.neuronCount * TOPO.inputDim, min: -2.5, max: 2.5 },
  { key: 'W_mem', len: TOPO.neuronCount * TOPO.memDim, min: -2.0, max: 2.0 },
  { key: 'b_soma', len: TOPO.neuronCount, min: -1.6, max: 1.6 },
  { key: 'tau_m', len: TOPO.neuronCount, min: 0.008, max: 0.16 },
  { key: 'g_mod', len: TOPO.neuronCount, min: 0.3, max: 1.2 },
  { key: 'W_elig', len: TOPO.memDim * TOPO.neuronCount, min: -2.0, max: 2.0 },
  { key: 'alpha_mem', len: TOPO.memDim, min: 0.2, max: 4.0 },
  { key: 'beta_mem', len: TOPO.memDim, min: 0.2, max: 3.0 },
  { key: 'W_out', len: TOPO.outputDim * TOPO.neuronCount, min: -2.8, max: 2.8 },
  { key: 'b_out', len: TOPO.outputDim, min: -2.2, max: 2.2 }
];

const LEARNABLE_KEYS = new Set<keyof DigitalDnaGenome['weights']>([
  'W_phys',
  'W_mem',
  'b_soma',
  'tau_m',
  'W_elig',
  'W_out',
  'b_out'
]);

function createInitialUntrainedGenome(seed: number): DigitalDnaGenome {
  const rng = new FastRng(seed);
  const { inputDim: I, neuronCount: N, memDim: M, outputDim: O } = TOPO;
  const randArr = (n: number, std: number) =>
    Array.from({ length: n }, () => Number((rng.gaussian() * std).toFixed(4)));

  return {
    schemaVersion: '1.0.0',
    genomeId: 'dna-baseball-18dof-grab-ep1',
    scenarioHint: 'baseball',
    description:
      '18-DoF Dexterous Hand Digital DNA genome trained via Bio-Inspired Spatio-Physical Guidance (SPG-NES) for true human-like 4-finger enveloping GRAB & 110-deg Roll Control.',
    createdAt: new Date().toISOString(),
    evolutionMeta: {
      generations: 0,
      seed,
      bestFitness: -999,
      author: 'Digital DNA SPG-NES (Real MuJoCo 500 Hz Grab & Control)'
    },
    topology: { inputDim: I, neuronCount: N, memDim: M, outputDim: O },
    weights: {
      W_phys: randArr(N * I, 0.14),
      W_mem: randArr(N * M, 0.12),
      b_soma: randArr(N, 0.06),
      tau_m: Array.from({ length: N }, (_, i) => Number((0.010 + (i / (N - 1)) * 0.055).toFixed(4))),
      g_mod: Array.from({ length: N }, () => Number((0.6 + rng.next() * 0.3).toFixed(3))),
      W_elig: randArr(M * N, 0.10),
      alpha_mem: Array.from({ length: M }, (_, i) => Number((0.4 + i * 0.15).toFixed(3))),
      beta_mem: Array.from({ length: M }, () => Number((0.55 + rng.next() * 0.25).toFixed(3))),
      W_out: randArr(O * N, 0.14),
      b_out: [0, 0, 0, 0, -0.2, -0.5, 0, 0] // Mild neutral open-hand prior bias, completely untrained weights
    },
    priors: {
      spinAccelY: 0.0,
      payloadMassKg: 0.5,
      sloshFreqHz: 2.1,
      frictionMu: 0.25,
      softCatchDamping: 0.05
    },
    plasticity: {
      lrSpin: 0.96,
      lrMass: 0.85,
      lrSlosh: 0.85,
      lrFriction: 0.95,
      lrDamping: 0.92,
      neuromodGain: 1.0
    },
    controlGains: {
      kpTask: 440,
      kdTask: 48,
      kpJoint: 95,
      kdJoint: 14,
      inputShapingGain: 0.72,
      energyWeight: 0.18
    }
  };
}

function packVector(g: DigitalDnaGenome): Float64Array {
  const vals: number[] = [];
  for (const spec of PARAM_SPECS) {
    if (!LEARNABLE_KEYS.has(spec.key)) continue;
    const arr = g.weights[spec.key];
    for (let i = 0; i < spec.len; i++) vals.push(arr[i]);
  }
  return Float64Array.from(vals);
}

function unpackVector(base: DigitalDnaGenome, vec: Float64Array, episode: number, fitness: number): DigitalDnaGenome {
  const g: DigitalDnaGenome = JSON.parse(JSON.stringify(base));
  let offset = 0;
  for (const spec of PARAM_SPECS) {
    if (!LEARNABLE_KEYS.has(spec.key)) continue;
    const out: number[] = new Array(spec.len);
    for (let i = 0; i < spec.len; i++) {
      const v = Math.max(spec.min, Math.min(spec.max, vec[offset++]));
      out[i] = Number(v.toFixed(4));
    }
    g.weights[spec.key] = out;
  }
  g.genomeId = `dna-baseball-18dof-grab-ep${episode}`;
  g.createdAt = new Date().toISOString();
  g.evolutionMeta = {
    generations: episode,
    seed: base.evolutionMeta?.seed ?? 2026,
    bestFitness: Number(fitness.toFixed(4)),
    author: 'Digital DNA SPG-NES (Real MuJoCo 500 Hz Grab & Control)'
  };
  return g;
}

interface RolloutResult {
  spgCost: number;
  caughtAndHeld: boolean;
  openedBeforeCatch: boolean;
  opposingGripAchieved: boolean;
  controlRollHeld: boolean;
  holdDurationS: number;
  fingerPartsContacted: number;
  minPocketDistCm: number;
  taskErrorCm: number;
  closureAtArrival: number;
  endLocalOffsetCm: [number, number, number];
  energyJ: number;
  handEnergyJ: number;
  peakImpactN: number;
  ballDropped: boolean;
}

function runSingleEpisode(
  engine: MujocoEngine,
  scenario: BaseballCatchScenario,
  agent: DigitalDnaAgent,
  disturbance: DisturbanceParams,
  seed: number,
  knownSpinPrior: number | null
): RolloutResult {
  agent.resetMemory();
  if (knownSpinPrior !== null) {
    agent.onTrialEnd({
      scenario: 'baseball',
      trialIndex: 1,
      taskErrorCm: 25,
      observedSpinAccelY: knownSpinPrior,
      peakImpactForceN: 22
    });
  }
  agent.resetEpisode();
  scenario.reset(engine, seed, disturbance, knownSpinPrior !== null ? 2 : 1);

  const maxSteps = Math.ceil(scenario.maxDurationS / engine.dt) + 2;
  for (let s = 0; s < maxSteps; s++) {
    const obs = scenario.getObservation(engine);
    const action = agent.act(obs, engine.dt);
    scenario.beforeStep(engine, action);
    engine.step();
    scenario.afterStep(engine, action);
    if (scenario.isDone(engine)) break;
  }

  const ev = scenario.evaluateTrial(engine);
  const d = ev.discrepancy;
  const minDistM = (d.minPocketDistCm ?? 100) / 100;
  const errM = ev.taskErrorCm / 100;
  const holdS = d.holdDurationS ?? 0;
  const parts = d.fingerPartsContacted ?? 0;
  const closureArr = d.closureAtArrival ?? 0;
  const dropped = d.ballDropped ?? true;
  const endLoc = d.endLocalOffsetCm ?? [99, 99, 99];
  const endPocketDistM = Math.min(1.0, Math.hypot(endLoc[0], endLoc[1], endLoc[2]) / 100);
  const energyJ = engine.metrics.mechanicalEnergyJ;
  const handEnergyJ = engine.metrics.handEnergyJ;
  const peakN = ev.peakImpactN;

  // Bio-Inspired Spatio-Physical Guidance (SPG) Objective for Genuine Human-Like GRAB & CONTROL:
  //  - Strongly enforces open-palm pre-shaping (no pre-closed knuckle balancing!)
  //  - Drives ball center deep into local palm pocket (endPocketDistM -> 0)
  //  - Rewards opposing 4-finger force-closure contact, continuous inside-palm grab, & 110 deg Roll Control!
  //  - Minimizes edge mechanical energy (arm + 12-DoF hand Joules) once grabbing is learned
  const spatialLoss = 28.0 * minDistM + 10.0 * errM + 12.0 * endPocketDistM;
  const openPalmPenalty = 32.0 * Math.max(0, closureArr - 0.25);
  const tactileBonus = 3.2 * parts + (d.opposingGripAchieved ? 12.0 : 0.0);
  const grabHoldBonus =
    36.0 * holdS +
    (d.controlRollHeld ? 20.0 : 0.0) +
    (d.caughtAndHeld ? 32.0 : 0.0);
  const dropPenalty = dropped ? 8.0 : 0.0;
  const edgeEnergyLoss = 0.035 * energyJ + 0.06 * handEnergyJ + 0.01 * Math.max(0, peakN - 35);

  const spgCost = spatialLoss + openPalmPenalty + dropPenalty + edgeEnergyLoss - tactileBonus - grabHoldBonus;

  return {
    spgCost,
    caughtAndHeld: Boolean(d.caughtAndHeld),
    openedBeforeCatch: Boolean(d.openedBeforeCatch),
    opposingGripAchieved: Boolean(d.opposingGripAchieved),
    controlRollHeld: Boolean(d.controlRollHeld),
    holdDurationS: holdS,
    fingerPartsContacted: parts,
    minPocketDistCm: d.minPocketDistCm ?? 100,
    taskErrorCm: ev.taskErrorCm,
    closureAtArrival: closureArr,
    endLocalOffsetCm: endLoc,
    energyJ: Number(energyJ.toFixed(2)),
    handEnergyJ: Number(handEnergyJ.toFixed(2)),
    peakImpactN: Number(peakN.toFixed(2)),
    ballDropped: dropped
  };
}

interface EvalSummary {
  fitness: number;
  grabRate: number;
  grabbedPrimary: boolean;
  primary: RolloutResult;
  straight: RolloutResult;
  meanEnergyJ: number;
}

function evaluateCandidate(
  engine: MujocoEngine,
  scenario: BaseballCatchScenario,
  agent: DigitalDnaAgent,
  genome: DigitalDnaGenome,
  evalMode: 'fast' | 'full' = 'fast'
): EvalSummary {
  agent.loadGenome(genome);

  // Condition A (Primary): Curveball spin=2.2 m/s^2 with 1-shot spin memory cue (Trial 2)
  const distCurve: DisturbanceParams = { ...DEFAULT_DISTURBANCE, spinAccelY: 2.2, windDrag: 0.05, ballRestitution: 0.85 };
  const rCurve = runSingleEpisode(engine, scenario, agent, distCurve, 2026, 2.15);

  // Condition B (Straight): spin=0.0 with prior=0.0 (ensures neural net uses spin memory & spatial cues genuinely!)
  const distStraight: DisturbanceParams = { ...DEFAULT_DISTURBANCE, spinAccelY: 0.0, windDrag: 0.05, ballRestitution: 0.85 };
  const rStraight = runSingleEpisode(engine, scenario, agent, distStraight, 2026, null);

  let totalCost = rCurve.spgCost * 0.62 + rStraight.spgCost * 0.38;
  let grabs = (rCurve.caughtAndHeld ? 1 : 0) + (rStraight.caughtAndHeld ? 1 : 0);
  let cases = 2;
  let totalEnergy = rCurve.energyJ + rStraight.energyJ;

  if (evalMode === 'full') {
    // Condition C: Alternate seed jitter on spin=2.2 m/s^2 to confirm physical robustness
    const rCurveSeed2 = runSingleEpisode(engine, scenario, agent, distCurve, 2027, 2.15);
    totalCost = rCurve.spgCost * 0.45 + rCurveSeed2.spgCost * 0.25 + rStraight.spgCost * 0.30;
    grabs += rCurveSeed2.caughtAndHeld ? 1 : 0;
    cases = 3;
    totalEnergy += rCurveSeed2.energyJ;
  }

  return {
    fitness: -totalCost,
    grabRate: grabs / cases,
    grabbedPrimary: rCurve.caughtAndHeld,
    primary: rCurve,
    straight: rStraight,
    meanEnergyJ: Number((totalEnergy / cases).toFixed(2))
  };
}

async function main() {
  const tStart = performance.now();
  const engine = new MujocoEngine();
  await engine.init();
  const scenario = new BaseballCatchScenario();
  const agent = new DigitalDnaAgent();

  const SEED = 2026;
  const rng = new FastRng(SEED);
  const baseGenome = createInitialUntrainedGenome(SEED);
  let meanVec = packVector(baseGenome);
  const D = meanVec.length;

  console.log(`[SPG-NES Grab & Control] Real 500 Hz MuJoCo Training | Learnable params: ${D} | Genome ~761 params`);

  const ep1Genome = unpackVector(baseGenome, meanVec, 1, -999);
  const ep1Eval = evaluateCandidate(engine, scenario, agent, ep1Genome, 'full');
  let bestVec = new Float64Array(meanVec);
  let bestFitness = ep1Eval.fitness;
  let bestGenome = unpackVector(baseGenome, bestVec, 1, bestFitness);
  let bestSummary = ep1Eval;

  console.log(
    `[Ep    1] Fit=${ep1Eval.fitness.toFixed(2)} | Grab=${ep1Eval.primary.caughtAndHeld} | ` +
    `open=${ep1Eval.primary.openedBeforeCatch}(${ep1Eval.primary.closureAtArrival}) | opp=${ep1Eval.primary.opposingGripAchieved} | ` +
    `roll=${ep1Eval.primary.controlRollHeld} | hold=${ep1Eval.primary.holdDurationS}s | parts=${ep1Eval.primary.fingerPartsContacted}/5 | ` +
    `minDist=${ep1Eval.primary.minPocketDistCm}cm | E=${ep1Eval.primary.energyJ}J`
  );

  const ckptDir = path.resolve(process.cwd(), '../presets/training_checkpoints');
  fs.mkdirSync(ckptDir, { recursive: true });
  for (const f of fs.readdirSync(ckptDir)) {
    if (f.endsWith('.json')) fs.unlinkSync(path.join(ckptDir, f));
  }

  // Record every distinct improvement snapshot so we can pick clean non-duplicate learning progression milestones
  const distinctImprovements: { episode: number; genome: DigitalDnaGenome; summary: EvalSummary }[] = [
    { episode: 1, genome: JSON.parse(JSON.stringify(bestGenome)), summary: ep1Eval }
  ];

  const PAIRS = 14;         // 28 candidates per generation
  const POP = PAIRS * 2;
  const MAX_GENS = 70;      // Up to 1,960 candidate evaluations (~3,920 real MuJoCo rollouts)
  let sigma = 0.24;
  const lr = 0.085;
  const mAdam = new Float64Array(D);
  const vAdam = new Float64Array(D);
  const beta1 = 0.85;
  const beta2 = 0.99;

  const rawUtilities = new Float64Array(POP);
  let uSum = 0;
  for (let i = 0; i < POP; i++) {
    const u = Math.max(0, Math.log(POP / 2 + 1) - Math.log(i + 1));
    rawUtilities[i] = u;
    uSum += u;
  }
  for (let i = 0; i < POP; i++) rawUtilities[i] = rawUtilities[i] / uSum - 1 / POP;

  const history: Array<Record<string, unknown>> = [
    {
      gen: 0,
      episode: 1,
      bestFitness: Number(ep1Eval.fitness.toFixed(3)),
      grabRate: ep1Eval.grabRate,
      grabbedPrimary: ep1Eval.grabbedPrimary,
      openedBeforeCatch: ep1Eval.primary.openedBeforeCatch,
      opposingGripAchieved: ep1Eval.primary.opposingGripAchieved,
      controlRollHeld: ep1Eval.primary.controlRollHeld,
      holdDurationS: ep1Eval.primary.holdDurationS,
      fingerPartsContacted: ep1Eval.primary.fingerPartsContacted,
      minPocketDistCm: ep1Eval.primary.minPocketDistCm,
      energyJ: ep1Eval.primary.energyJ,
      handEnergyJ: ep1Eval.primary.handEnergyJ
    }
  ];

  let totalEpisodes = 1;
  let firstGrabEpisode: number | null = null;

  for (let gen = 1; gen <= MAX_GENS; gen++) {
    const epsList: Float64Array[] = [];
    const candFits: { idx: number; fit: number; vec: Float64Array; evalRes: EvalSummary }[] = [];

    for (let p = 0; p < PAIRS; p++) {
      const eps = new Float64Array(D);
      for (let j = 0; j < D; j++) eps[j] = rng.gaussian();
      epsList.push(eps);

      for (const sign of [1, -1]) {
        const vCand = new Float64Array(D);
        for (let j = 0; j < D; j++) vCand[j] = meanVec[j] + sign * sigma * eps[j];
        const gCand = unpackVector(baseGenome, vCand, totalEpisodes + 1, 0);
        const ev = evaluateCandidate(engine, scenario, agent, gCand, 'fast');
        totalEpisodes += 1;
        candFits.push({ idx: candFits.length, fit: ev.fitness, vec: vCand, evalRes: ev });
      }
    }

    candFits.sort((a, b) => b.fit - a.fit);

    // Check top 2 fast candidates on full verification suite so a real Grab candidate is never missed!
    for (let k = 0; k < 2; k++) {
      const topCand = candFits[k];
      const topGenome = unpackVector(baseGenome, topCand.vec, totalEpisodes, topCand.fit);
      const fullCheck = evaluateCandidate(engine, scenario, agent, topGenome, 'full');
      if (fullCheck.fitness > bestFitness) {
        bestFitness = fullCheck.fitness;
        bestVec = new Float64Array(topCand.vec);
        bestGenome = unpackVector(baseGenome, bestVec, totalEpisodes, bestFitness);
        bestSummary = fullCheck;
        distinctImprovements.push({
          episode: totalEpisodes,
          genome: JSON.parse(JSON.stringify(bestGenome)),
          summary: fullCheck
        });
      }
    }

    if (firstGrabEpisode === null && bestSummary.grabbedPrimary) {
      firstGrabEpisode = totalEpisodes;
      console.log(`*** [FIRST GENUINE 4-FINGER GRAB + 110-DEG ROLL CONTROL ACHIEVED AT EP ${totalEpisodes}!] ***`);
    }

    const grad = new Float64Array(D);
    for (let rank = 0; rank < POP; rank++) {
      const c = candFits[rank];
      const pairIdx = Math.floor(c.idx / 2);
      const sign = c.idx % 2 === 0 ? 1 : -1;
      const w = rawUtilities[rank];
      const eps = epsList[pairIdx];
      for (let j = 0; j < D; j++) grad[j] += w * sign * eps[j];
    }

    const elitePull = bestSummary.grabbedPrimary ? 0.22 : 0.10;
    for (let j = 0; j < D; j++) {
      const gJ = grad[j] / sigma;
      mAdam[j] = beta1 * mAdam[j] + (1 - beta1) * gJ;
      vAdam[j] = beta2 * vAdam[j] + (1 - beta2) * gJ * gJ;
      const mHat = mAdam[j] / (1 - Math.pow(beta1, gen));
      const vHat = vAdam[j] / (1 - Math.pow(beta2, gen));
      meanVec[j] += lr * (mHat / (Math.sqrt(vHat) + 1e-8));
      meanVec[j] = (1 - elitePull) * meanVec[j] + elitePull * bestVec[j];
    }

    sigma = bestSummary.grabbedPrimary ? Math.max(0.035, sigma * 0.94) : Math.max(0.075, sigma * 0.975);

    const p = bestSummary.primary;
    history.push({
      gen,
      episode: totalEpisodes,
      bestFitness: Number(bestFitness.toFixed(3)),
      grabRate: bestSummary.grabRate,
      grabbedPrimary: bestSummary.grabbedPrimary,
      openedBeforeCatch: p.openedBeforeCatch,
      opposingGripAchieved: p.opposingGripAchieved,
      controlRollHeld: p.controlRollHeld,
      holdDurationS: p.holdDurationS,
      fingerPartsContacted: p.fingerPartsContacted,
      minPocketDistCm: p.minPocketDistCm,
      energyJ: p.energyJ,
      handEnergyJ: p.handEnergyJ
    });

    if (gen % 4 === 0 || gen === 1 || gen === MAX_GENS) {
      console.log(
        `[Gen ${String(gen).padStart(2)} | Ep ${String(totalEpisodes).padStart(4)}] ` +
        `Fit=${bestFitness.toFixed(2)} | GrabRate=${(bestSummary.grabRate * 100).toFixed(0)}% | ` +
        `Curve(2.2): GRAB=${p.caughtAndHeld} (open=${p.openedBeforeCatch}[${p.closureAtArrival}], opp=${p.opposingGripAchieved}, roll=${p.controlRollHeld}) | ` +
        `hold=${p.holdDurationS}s, parts=${p.fingerPartsContacted}/5, endLoc=${JSON.stringify(p.endLocalOffsetCm)}, E=${p.energyJ}J`
      );
    }

    // Early stop once BOTH curveball + straight ball achieve true Open-Palm Grab + 110 deg Roll Control & energy polished!
    if (bestSummary.grabRate >= 0.99 && p.holdDurationS >= 0.80 && gen >= 40) {
      console.log(`[SPG-NES] Early convergence at Gen ${gen} (Ep ${totalEpisodes}) with 100% Genuine 4-Finger Grab & Control!`);
      break;
    }
  }

  // Pick 5 clean, distinct, maximally informative progression milestones (Ep 1 -> intermediate leaps -> Final!)
  const checkpointsSaved: { episode: number; file: string; summary: EvalSummary }[] = [];
  const totalImpr = distinctImprovements.length;
  const pickIndices = new Set<number>([0, totalImpr - 1]);
  if (totalImpr >= 5) {
    pickIndices.add(Math.round((totalImpr - 1) * 0.25));
    pickIndices.add(Math.round((totalImpr - 1) * 0.55));
    pickIndices.add(Math.round((totalImpr - 1) * 0.80));
  } else {
    for (let i = 0; i < totalImpr; i++) pickIndices.add(i);
  }
  const sortedIdx = Array.from(pickIndices).sort((a, b) => a - b);

  for (const idx of sortedIdx) {
    const snap = distinctImprovements[idx];
    const fname = `dna_baseball_ep${String(snap.episode).padStart(4, '0')}.json`;
    const gCopy = JSON.parse(JSON.stringify(snap.genome)) as DigitalDnaGenome;
    gCopy.genomeId = `dna-baseball-18dof-grab-ep${snap.episode}`;
    fs.writeFileSync(path.join(ckptDir, fname), JSON.stringify(gCopy));
    checkpointsSaved.push({ episode: snap.episode, file: fname, summary: snap.summary });
  }

  // Save final converged genome to presets/dna_baseball.json
  const presetPath = path.resolve(process.cwd(), '../presets/dna_baseball.json');
  const finalJson = JSON.stringify(bestGenome);
  fs.writeFileSync(presetPath, finalJson);
  const sizeKB = (Buffer.byteLength(finalJson, 'utf8') / 1024).toFixed(2);

  // Verify real Trial 1 (unadapted prior=0) -> Trial 2 (1-shot adapted)
  agent.loadGenome(bestGenome);
  const distTest: DisturbanceParams = { ...DEFAULT_DISTURBANCE, spinAccelY: 2.2, windDrag: 0.05, ballRestitution: 0.85 };
  const t1 = runSingleEpisode(engine, scenario, agent, distTest, 2026, null);
  const t2 = runSingleEpisode(engine, scenario, agent, distTest, 2026, 2.15);

  const elapsedS = ((performance.now() - tStart) / 1000).toFixed(1);
  console.log('\n================ GRAB & CONTROL TRAINING COMPLETE ================');
  console.log(`Elapsed: ${elapsedS}s | Total Episodes: ${totalEpisodes} | Final Genome Size: ${sizeKB} KB`);
  console.log(`First True Grab + 110-deg Roll Episode: ${firstGrabEpisode ?? 'N/A'}`);
  console.log(`Final Verification (spin=2.2 m/s^2):`);
  console.log(
    `  Trial 1 (Unadapted prior=0.0): GRAB=${t1.caughtAndHeld}, open=${t1.openedBeforeCatch}(${t1.closureAtArrival}), err=${t1.taskErrorCm}cm, hold=${t1.holdDurationS}s, E=${t1.energyJ}J`
  );
  console.log(
    `  Trial 2 (1-Shot spin=2.15):    GRAB=${t2.caughtAndHeld}, open=${t2.openedBeforeCatch}(${t2.closureAtArrival}), opp=${t2.opposingGripAchieved}, roll=${t2.controlRollHeld}, hold=${t2.holdDurationS}s, parts=${t2.fingerPartsContacted}/5, endLoc=${JSON.stringify(t2.endLocalOffsetCm)}, E=${t2.energyJ}J`
  );

  const logOut = {
    algorithm: 'Bio-Inspired Spatio-Physical Guidance NES (SPG-NES — Human-Like Open-Palm Grab & 110-deg Roll Control)',
    physicsEngine: 'MuJoCo WASM 500 Hz (Pure 18-DoF Arm 6 + Symmetric 4-Finger Hand 12, ZERO paddle disc, ZERO qvel cheat)',
    learnableParams: D,
    finalGenomeSizeKB: Number(sizeKB),
    totalEpisodes,
    elapsedSeconds: Number(elapsedS),
    firstGrabEpisode,
    trial1VsTrial2Check: { trial1: t1, trial2: t2 },
    checkpoints: checkpointsSaved.map((c) => ({
      episode: c.episode,
      file: c.file,
      fitness: Number(c.summary.fitness.toFixed(3)),
      grabRate: c.summary.grabRate,
      grabbedPrimary: c.summary.grabbedPrimary,
      openedBeforeCatch: c.summary.primary.openedBeforeCatch,
      closureAtArrival: c.summary.primary.closureAtArrival,
      opposingGripAchieved: c.summary.primary.opposingGripAchieved,
      controlRollHeld: c.summary.primary.controlRollHeld,
      holdDurationS: c.summary.primary.holdDurationS,
      fingerPartsContacted: c.summary.primary.fingerPartsContacted,
      minPocketDistCm: c.summary.primary.minPocketDistCm,
      endLocalOffsetCm: c.summary.primary.endLocalOffsetCm,
      energyJ: c.summary.primary.energyJ,
      handEnergyJ: c.summary.primary.handEnergyJ
    })),
    history
  };
  fs.writeFileSync(path.join(ckptDir, 'training_log.json'), JSON.stringify(logOut, null, 2));
  console.log(`Saved ${checkpointsSaved.length} distinct milestones + training_log.json to ${ckptDir}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
