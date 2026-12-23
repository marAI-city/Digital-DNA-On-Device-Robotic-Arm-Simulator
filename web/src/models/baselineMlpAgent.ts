import type {
  AgentAction,
  AgentObservation,
  DigitalDnaGenome,
  FootprintStats,
  LatentPhysicsEstimate,
  NeuromodulationSignal,
  PhysicalDiscrepancy
} from '../types';
import { SeededRNG } from '../utils/prng';
import { computeHandSynergyTorques } from './handSynergy';
import type { AgentInternalState, BaseAgent } from './baseAgent';

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

/**
 * Baseline 1: Static 3-Layer MLP for 18-DoF Arm+Hand (~166.7K params, ~651 KB float32 weights, ~333 KFLOPs/step).
 * Runs a genuine 3-layer forward pass (30 -> 384 -> 384 -> 18) every control step to measure real CPU latency,
 * combined with fixed nominal priors and ZERO 1-shot adaptation.
 */
export class BaselineMlpAgent implements BaseAgent {
  public readonly kind = 'baseline_mlp' as const;
  public readonly name = 'Baseline Static MLP (167K, 651 KB)';

  private readonly d0 = 30;
  private readonly d1 = 384;
  private readonly d2 = 384;
  private readonly d3 = 18;

  private w1: Float32Array;
  private b1: Float32Array;
  private w2: Float32Array;
  private b2: Float32Array;
  private w3: Float32Array;
  private b3: Float32Array;

  private h1: Float32Array;
  private h2: Float32Array;
  private out: Float32Array;
  private inp: Float32Array;
  private torqueBuf = new Float64Array(6);

  private readonly fixedPriors: LatentPhysicsEstimate = {
    spinAccelY: 0.0,
    payloadMassKg: 0.45,
    sloshFreqHz: 2.4,
    frictionMu: 0.28,
    softCatchDamping: 0.05
  };

  private readonly paramCount: number;
  private readonly sizeKB: number;
  private lastInferenceMs = 0;
  private avgInferenceMs = 0;
  private samples = 0;

  constructor(seed = 42) {
    const rng = new SeededRNG(seed);
    this.w1 = new Float32Array(this.d1 * this.d0);
    this.b1 = new Float32Array(this.d1);
    this.w2 = new Float32Array(this.d2 * this.d1);
    this.b2 = new Float32Array(this.d2);
    this.w3 = new Float32Array(this.d3 * this.d2);
    this.b3 = new Float32Array(this.d3);

    for (let i = 0; i < this.w1.length; i++) this.w1[i] = rng.gaussian(0, 0.08);
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = rng.gaussian(0, 0.05);
    for (let i = 0; i < this.w3.length; i++) this.w3[i] = rng.gaussian(0, 0.05);

    this.h1 = new Float32Array(this.d1);
    this.h2 = new Float32Array(this.d2);
    this.out = new Float32Array(this.d3);
    this.inp = new Float32Array(this.d0);

    this.paramCount =
      this.w1.length + this.b1.length + this.w2.length + this.b2.length + this.w3.length + this.b3.length;
    this.sizeKB = Number(((this.paramCount * 4) / 1024).toFixed(1)); // Float32 binary footprint (~590-605 KB)
  }

  loadGenome(_genome: DigitalDnaGenome): void {
    // Static MLP ignores Digital DNA genome loading
  }

  exportGenome(): DigitalDnaGenome | null {
    return null;
  }

  resetMemory(): void {
    this.avgInferenceMs = 0;
    this.lastInferenceMs = 0;
    this.samples = 0;
  }

  resetEpisode(): void {
    // Stateless static policy
  }

  private forwardMlp(obs: AgentObservation): void {
    for (let i = 0; i < 6; i++) {
      this.inp[i] = obs.q[i] / Math.PI;
      this.inp[6 + i] = clamp(obs.qd[i] / 5, -2, 2);
    }
    for (let i = 0; i < 12; i++) {
      this.inp[12 + i] = (obs.handQ[i] ?? 0) / Math.PI;
    }
    this.inp[24] = obs.targetPos[0] - obs.eePos[0];
    this.inp[25] = obs.targetPos[1] - obs.eePos[1];
    this.inp[26] = obs.targetPos[2] - obs.eePos[2];
    this.inp[27] = obs.objectVel[0] * 0.25;
    this.inp[28] = obs.objectVel[1] * 0.25;
    this.inp[29] = obs.objectVel[2] * 0.25;

    // Layer 1: ReLU(W1 * x + b1)
    for (let i = 0; i < this.d1; i++) {
      let s = this.b1[i];
      const off = i * this.d0;
      for (let j = 0; j < this.d0; j++) s += this.w1[off + j] * this.inp[j];
      this.h1[i] = s > 0 ? s : 0;
    }

    // Layer 2: ReLU(W2 * h1 + b2)
    for (let i = 0; i < this.d2; i++) {
      let s = this.b2[i];
      const off = i * this.d1;
      for (let j = 0; j < this.d1; j++) s += this.w2[off + j] * this.h1[j];
      this.h2[i] = s > 0 ? s : 0;
    }

    // Layer 3: tanh(W3 * h2 + b3)
    for (let i = 0; i < this.d3; i++) {
      let s = this.b3[i];
      const off = i * this.d2;
      for (let j = 0; j < this.d2; j++) s += this.w3[off + j] * this.h2[j];
      this.out[i] = Math.tanh(s);
    }
  }

  act(obs: AgentObservation, _dt: number): AgentAction {
    const t0 = performance.now();
    this.forwardMlp(obs);

    let desiredPos: [number, number, number] = [...obs.targetPos];
    let desiredVel: [number, number, number] = [0, 0, 0];
    let predictedTarget: [number, number, number] | undefined;
    let commandedImpulseVel: number | undefined;
    let wrist1Target = -0.2;
    let gravityMismatchZ = 0;

    if (obs.scenario === 'baseball') {
      const planeX = obs.extra.interceptPlaneX ?? 0.58;
      const launchX = obs.extra.launchX ?? 2.42;
      const launchY = obs.extra.launchY ?? 0.0;
      const launchZ = obs.extra.launchZ ?? 0.86;
      const launchVx = obs.extra.launchVx ?? -3.45;
      const launchVy = obs.extra.launchVy ?? 0.0;
      const launchVz = obs.extra.launchVz ?? 2.35;
      const tFlight = Math.max(0.2, (planeX - launchX) / launchVx);

      // Static parabolic assumption (spin = 0, no soft catch!)
      const predY = launchY + launchVy * tFlight;
      const predZ = clamp(launchZ + launchVz * tFlight - 0.5 * 9.81 * tFlight * tFlight, 0.34, 0.96);
      predictedTarget = [planeX, predY, predZ];
      desiredPos = [planeX, predY, predZ];
      wrist1Target = -(obs.q[1] + obs.q[2]);
    } else if (obs.scenario === 'slosh_cup') {
      const startX = obs.extra.startX ?? 0.54;
      const startY = obs.extra.startY ?? -0.34;
      const startZ = obs.extra.startZ ?? 0.50;
      const goalX = obs.extra.goalX ?? 0.54;
      const goalY = obs.extra.goalY ?? 0.34;
      const goalZ = obs.extra.goalZ ?? 0.50;
      const truePayloadKg = obs.extra.truePayloadKg ?? 0.45;

      // Static MLP assumes nominal 0.45 kg and uses unshaped trajectory
      gravityMismatchZ = (truePayloadKg - this.fixedPriors.payloadMassKg) * 9.81;
      const T = 0.72;
      const u = clamp(obs.simTime / T, 0, 1);
      const s = u < 0.5 ? 2 * u * u : 1 - 2 * (1 - u) * (1 - u);
      const sd = (u < 0.5 ? 4 * u : 4 * (1 - u)) / T;
      desiredPos = [
        startX + (goalX - startX) * s,
        startY + (goalY - startY) * s,
        startZ + (goalZ - startZ) * s
      ];
      desiredVel = [0, (goalY - startY) * sd, 0];
      wrist1Target = -(obs.q[1] + obs.q[2]);
    } else {
      // Curling with fixed frictionMu = 0.28
      const puckStartX = obs.extra.puckStartX ?? 0.62;
      const targetDist = obs.extra.targetDistance ?? 1.15;
      const tableZ = obs.extra.tableZ ?? 0.322;
      const struck = (obs.extra.strikeOccurred ?? 0) > 0.5;
      const reqVel = Math.sqrt(2 * this.fixedPriors.frictionMu * 9.81 * targetDist);
      commandedImpulseVel = reqVel;

      if (!struck) {
        const u = clamp(obs.simTime / 0.34, 0, 1);
        desiredPos = [0.45 + (puckStartX + 0.02 - 0.45) * u, 0, tableZ + 0.005];
        desiredVel = [Math.min(2.6, reqVel * 0.58), 0, 0];
      } else {
        desiredPos = [puckStartX - 0.03, 0, tableZ + 0.02];
      }
      wrist1Target = Math.PI / 2 - (obs.q[1] + obs.q[2]);
    }

    const kp = 340;
    const kd = 38;
    const fx = kp * (desiredPos[0] - obs.eePos[0]) + kd * (desiredVel[0] - obs.eeVel[0]);
    const fy = kp * (desiredPos[1] - obs.eePos[1]) + kd * (desiredVel[1] - obs.eeVel[1]);
    const fz = kp * (desiredPos[2] - obs.eePos[2]) + kd * (desiredVel[2] - obs.eeVel[2]) - gravityMismatchZ;

    const tau = this.torqueBuf;
    const qHome = [0.0, 0.35, 1.45, wrist1Target, 0.0, 0.0];
    for (let i = 0; i < 6; i++) {
      const jtF = obs.jacP[i] * fx + obs.jacP[6 + i] * fy + obs.jacP[12 + i] * fz;
      const posture =
        i === 3
          ? 24 * (wrist1Target - obs.q[3]) - 3.2 * obs.qd[3]
          : i >= 4
            ? 18 * (0 - obs.q[i]) - 2.4 * obs.qd[i]
            : 4 * (qHome[i] - obs.q[i]) - 3.5 * obs.qd[i];
      tau[i] = obs.qfrcBias[i] + jtF + posture + this.out[i] * 1.5;
    }

    // Static fixed hand grasp (no adaptation to mass or soft catch)
    const staticClosure = obs.scenario === 'slosh_cup' ? 0.55 : obs.scenario === 'curling' ? 0.2 : 0.15;
    const { handTorques } = computeHandSynergyTorques(obs, staticClosure, 1.0, 0);
    for (let i = 0; i < Math.min(handTorques.length, 15); i++) {
      handTorques[i] += (this.out[6 + (i % 12)] ?? 0) * 0.15;
    }

    const elapsed = performance.now() - t0;
    this.lastInferenceMs = elapsed;
    this.samples += 1;
    this.avgInferenceMs += (elapsed - this.avgInferenceMs) / this.samples;

    return {
      torques: tau,
      handTorques,
      predictedTargetPos: predictedTarget,
      desiredEePos: desiredPos,
      commandedImpulseVel,
      handGraspClosure: staticClosure
    };
  }

  onTrialEnd(_discrepancy: PhysicalDiscrepancy): void {
    // Static baseline MLP has no online 1-shot adaptation!
  }

  onUserFeedback(_signal: NeuromodulationSignal): void {
    // Static baseline MLP cannot process natural-language neuromodulation!
  }

  getFootprintStats(): FootprintStats {
    const flopsPerStep =
      2 * (this.d0 * this.d1 + this.d1 * this.d2 + this.d2 * this.d3) +
      (this.d1 + this.d2 + this.d3);
    return {
      name: this.name,
      shortName: 'Static MLP (21-DoF)',
      kind: this.kind,
      totalDofs: 21,
      armDofs: 6,
      handDofs: 15,
      paramCount: this.paramCount,
      sizeKB: this.sizeKB,
      flopsPerStep,
      flopsPerSec500Hz: flopsPerStep * 500,
      avgInferenceMs: Number(this.avgInferenceMs.toFixed(4)),
      lastInferenceMs: Number(this.lastInferenceMs.toFixed(4)),
      oneShotCapable: false,
      latencyInjectionMs: 0
    };
  }

  getInternalState(): AgentInternalState {
    return {
      neuronActivity: Array.from(this.out, (v) => Number(v.toFixed(3))),
      memoryTrace: [0, 0, 0, 0, 0, 0, 0, 0],
      neuromodLevel: 0,
      estimatedPhysics: { ...this.fixedPriors },
      adaptationCount: 0,
      userHintsApplied: 0
    };
  }
}
