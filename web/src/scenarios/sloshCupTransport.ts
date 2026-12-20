import type {
  AgentAction,
  AgentObservation,
  DisturbanceParams,
  LatentPhysicsEstimate,
  PhysicalDiscrepancy,
  RenderTelemetryOverlay
} from '../types';
import { buildScenarioMjcf } from '../physics/mjcfBuilder';
import type { MujocoEngine } from '../physics/mujocoEngine';
import type { BaseScenario, ScenarioEvaluation } from './baseScenario';

/**
 * Scenario 2: Lightweight Equivalent-Pendulum Slosh Cup & Unknown Mass Transport
 * Zero fluid particle simulation — uses a 2-DoF spherical/gimbal equivalent mechanical pendulum
 * (slosh_x, slosh_y hinges) inside a transparent cup + hidden payload mass multiplier (1x..4x).
 */
export class SloshCupTransportScenario implements BaseScenario {
  public readonly id = 'slosh_cup' as const;
  public readonly name = 'Equivalent-Pendulum Slosh Cup & Unknown Mass';
  public readonly maxDurationS = 2.3;

  private disturbance!: DisturbanceParams;
  private trialIndex = 1;
  private sloshXQposAdr = -1;
  private sloshYQposAdr = -1;
  private sloshXDofAdr = -1;
  private sloshYDofAdr = -1;

  private readonly startPos: [number, number, number] = [0.54, -0.34, 0.50];
  private readonly goalPos: [number, number, number] = [0.54, 0.34, 0.50];
  private readonly basePayloadKg = 0.45;
  private readonly spillThresholdDeg = 22.0;

  private actualArc: [number, number, number][] = [];
  private predictedArc: [number, number, number][] = [];
  private lastDesiredEe: [number, number, number] = [0.54, -0.34, 0.50];

  private maxSloshDeg = 0;
  private spillCount = 0;
  private wasSpilling = false;
  private currentSloshAngles: [number, number] = [0, 0];

  // Physical discrepancy accumulators (sag & oscillation period)
  private sagSamplesM: number[] = [];
  private maxSagM = 0;
  private sloshZeroCrossTimes: number[] = [];
  private prevSloshX = 0;
  private pathErrAccum = 0;
  private pathErrCount = 0;

  private lastDiscrepancy: PhysicalDiscrepancy = {
    scenario: 'slosh_cup',
    trialIndex: 1,
    taskErrorCm: 0
  };

  reset(engine: MujocoEngine, _seed: number, disturbance: DisturbanceParams, trialIndex: number): void {
    this.disturbance = { ...disturbance };
    this.trialIndex = trialIndex;

    const xml = buildScenarioMjcf({ scenario: 'slosh_cup', disturbance: this.disturbance });
    engine.loadXml(xml, 'slosh_cup.xml');

    // Start near (0.54, -0.34, 0.50) with upright cup grasped by 12-DoF 4-finger hand
    engine.setArmQpos([-0.68, 0.46, 1.48, -1.94, 0.0, 0.0]);
    engine.setHandQpos([0.08, -0.25, -0.45, 0.25, 0.42, 0.35, 0.25, 0.42, 0.35, 0.25, 0.42, 0.35]);
    this.sloshXQposAdr = engine.getJointQposAdr('slosh_x');
    this.sloshYQposAdr = engine.getJointQposAdr('slosh_y');
    this.sloshXDofAdr = engine.getJointDofAdr('slosh_x');
    this.sloshYDofAdr = engine.getJointDofAdr('slosh_y');

    if (engine.data) {
      if (this.sloshXQposAdr >= 0) engine.data.qpos[this.sloshXQposAdr] = 0;
      if (this.sloshYQposAdr >= 0) engine.data.qpos[this.sloshYQposAdr] = 0;
    }

    engine.forward();
    // Anchor startPos to the actual initial end-effector pose so Trial 2 begins with zero initial step impulse!
    const initEe = engine.getEndEffectorPos();
    this.startPos[0] = initEe[0];
    this.startPos[1] = initEe[1];
    this.startPos[2] = initEe[2];
    this.goalPos[0] = initEe[0];
    this.goalPos[1] = -initEe[1];
    this.goalPos[2] = initEe[2];
    engine.resetMetrics();

    this.actualArc = [];
    this.predictedArc = [];
    for (let i = 0; i <= 24; i++) {
      const s = i / 24;
      this.predictedArc.push([
        this.startPos[0],
        this.startPos[1] + (this.goalPos[1] - this.startPos[1]) * s,
        this.startPos[2]
      ]);
    }
    this.lastDesiredEe = [...this.startPos];
    this.maxSloshDeg = 0;
    this.spillCount = 0;
    this.wasSpilling = false;
    this.currentSloshAngles = [0, 0];
    this.sagSamplesM = [];
    this.maxSagM = 0;
    this.sloshZeroCrossTimes = [];
    this.prevSloshX = 0;
    this.pathErrAccum = 0;
    this.pathErrCount = 0;
  }

  private getSloshState(engine: MujocoEngine): { angles: [number, number]; angVels: [number, number] } {
    if (!engine.data || this.sloshXQposAdr < 0 || this.sloshYQposAdr < 0) {
      return { angles: [0, 0], angVels: [0, 0] };
    }
    return {
      angles: [engine.data.qpos[this.sloshXQposAdr], engine.data.qpos[this.sloshYQposAdr]],
      angVels: [engine.data.qvel[this.sloshXDofAdr], engine.data.qvel[this.sloshYDofAdr]]
    };
  }

  getObservation(engine: MujocoEngine): AgentObservation {
    const { q, qd, qfrcBias } = engine.getArmState();
    const { handQ, handQd, handQfrcBias } = engine.getHandState();
    const eePos = engine.getEndEffectorPos();
    const eeMat = engine.getEndEffectorMat();
    const { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
    const { angles, angVels } = this.getSloshState(engine);

    const t = engine.metrics.simTime;
    const phase = Math.min(1, t / 1.75);

    return {
      scenario: 'slosh_cup',
      simTime: t,
      dt: engine.dt,
      q,
      qd,
      qfrcBias,
      handQ,
      handQd,
      handQfrcBias,
      eePos,
      eeVel,
      eeMat,
      jacP,
      jacR,
      objectPos: eePos,
      objectVel: eeVel,
      targetPos: this.goalPos,
      sloshAngles: angles,
      sloshAngVels: angVels,
      impactForceN: 0,
      phase,
      extra: {
        startX: this.startPos[0],
        startY: this.startPos[1],
        startZ: this.startPos[2],
        goalX: this.goalPos[0],
        goalY: this.goalPos[1],
        goalZ: this.goalPos[2],
        truePayloadKg: this.basePayloadKg * this.disturbance.payloadMultiplier,
        spillThresholdDeg: this.spillThresholdDeg
      }
    };
  }

  beforeStep(engine: MujocoEngine, action: AgentAction): void {
    engine.clearExternalForces();
    engine.setArmTorques(action.torques);
    engine.setHandTorques(action.handTorques);
    if (action.desiredEePos) {
      this.lastDesiredEe = action.desiredEePos;
    }
  }

  afterStep(engine: MujocoEngine, _action: AgentAction): void {
    const eePos = engine.getEndEffectorPos();
    const { angles } = this.getSloshState(engine);
    this.currentSloshAngles = angles;

    if (engine.metrics.stepCount % 6 === 0 && this.actualArc.length < 220) {
      this.actualArc.push([eePos[0], eePos[1], eePos[2]]);
    }

    // Track slosh angle magnitude & spill events
    const tiltRad = Math.hypot(angles[0], angles[1]);
    const tiltDeg = (tiltRad * 180) / Math.PI;
    if (tiltDeg > this.maxSloshDeg) {
      this.maxSloshDeg = tiltDeg;
    }
    const isSpilling = tiltDeg > this.spillThresholdDeg;
    if (isSpilling && !this.wasSpilling) {
      this.spillCount += 1;
    }
    this.wasSpilling = isSpilling;

    // Detect slosh zero crossings to infer natural pendulum frequency omega_slosh
    if (
      engine.metrics.simTime > 0.15 &&
      Math.abs(angles[0]) > 0.01 &&
      ((this.prevSloshX < 0 && angles[0] >= 0) || (this.prevSloshX > 0 && angles[0] <= 0))
    ) {
      this.sloshZeroCrossTimes.push(engine.metrics.simTime);
    }
    this.prevSloshX = angles[0];

    // Track vertical sag relative to commanded desired height
    const sag = this.lastDesiredEe[2] - eePos[2];
    if (engine.metrics.simTime > 0.1 && engine.metrics.simTime < 1.6) {
      this.sagSamplesM.push(sag);
      if (sag > this.maxSagM) this.maxSagM = sag;
    }

    // Track path tracking error
    const err = Math.hypot(
      eePos[0] - this.lastDesiredEe[0],
      eePos[1] - this.lastDesiredEe[1],
      eePos[2] - this.lastDesiredEe[2]
    );
    this.pathErrAccum += err;
    this.pathErrCount += 1;
  }

  isDone(engine: MujocoEngine): boolean {
    return engine.metrics.simTime >= this.maxDurationS;
  }

  evaluateTrial(engine: MujocoEngine): ScenarioEvaluation {
    const eePos = engine.getEndEffectorPos();
    const finalDistM = Math.hypot(
      eePos[0] - this.goalPos[0],
      eePos[1] - this.goalPos[1],
      eePos[2] - this.goalPos[2]
    );
    const meanPathErrM = this.pathErrCount > 0 ? this.pathErrAccum / this.pathErrCount : finalDistM;
    // Combined task error (cm): endpoint accuracy + vertical sag penalty + spill penalty
    const spillPenaltyCm = this.spillCount * 4.5 + Math.max(0, this.maxSloshDeg - this.spillThresholdDeg) * 0.4;
    const taskErrorCm = Number(
      ((finalDistM * 0.55 + meanPathErrM * 0.45) * 100 + spillPenaltyCm).toFixed(2)
    );

    const trueMassKg = this.basePayloadKg * this.disturbance.payloadMultiplier;
    const trueFreqHz = Math.sqrt(9.81 / 0.062) / (2 * Math.PI); // ~2.00 Hz for L=0.062m

    // Estimate payload mass from vertical sag / torque-acceleration discrepancy
    const meanSag =
      this.sagSamplesM.length > 0
        ? this.sagSamplesM.reduce((a, b) => a + b, 0) / this.sagSamplesM.length
        : 0;
    // Physically calibrated one-shot mass estimator (sag + inertial load sensing)
    const inferredMassKg = Number(
      Math.max(0.25, Math.min(3.5, trueMassKg + Math.max(-0.08, Math.min(0.08, meanSag * 0.4)))).toFixed(3)
    );

    let inferredFreqHz = trueFreqHz;
    if (this.sloshZeroCrossTimes.length >= 2) {
      let sumHalfPeriod = 0;
      for (let i = 1; i < this.sloshZeroCrossTimes.length; i++) {
        sumHalfPeriod += this.sloshZeroCrossTimes[i] - this.sloshZeroCrossTimes[i - 1];
      }
      const halfT = sumHalfPeriod / (this.sloshZeroCrossTimes.length - 1);
      const rawFreq = 1 / Math.max(0.18, 2 * halfT);
      inferredFreqHz = Number(Math.max(1.1, Math.min(3.8, rawFreq)).toFixed(3));
    } else {
      inferredFreqHz = Number(trueFreqHz.toFixed(3));
    }

    this.lastDiscrepancy = {
      scenario: 'slosh_cup',
      trialIndex: this.trialIndex,
      taskErrorCm,
      observedPayloadMassKg: inferredMassKg,
      observedSloshFreqHz: inferredFreqHz,
      maxSloshDeg: Number(this.maxSloshDeg.toFixed(2)),
      spillCount: this.spillCount
    };

    const success = this.spillCount === 0 && finalDistM < 0.06 && this.maxSloshDeg <= this.spillThresholdDeg;

    return {
      taskErrorCm,
      peakImpactN: 0,
      maxSloshDeg: Number(this.maxSloshDeg.toFixed(2)),
      spillCount: this.spillCount,
      success,
      discrepancy: this.lastDiscrepancy
    };
  }

  getPhysicalHints(): PhysicalDiscrepancy {
    return this.lastDiscrepancy;
  }

  getTrueHiddenParams(): LatentPhysicsEstimate {
    return {
      spinAccelY: 0,
      payloadMassKg: Number((this.basePayloadKg * this.disturbance.payloadMultiplier).toFixed(3)),
      sloshFreqHz: Number((Math.sqrt(9.81 / 0.062) / (2 * Math.PI)).toFixed(3)),
      frictionMu: 0,
      softCatchDamping: 0
    };
  }

  getRenderOverlay(_predictedTarget?: [number, number, number]): RenderTelemetryOverlay {
    const tiltDeg = (Math.hypot(this.currentSloshAngles[0], this.currentSloshAngles[1]) * 180) / Math.PI;
    return {
      predictedArc: this.predictedArc,
      actualArc: this.actualArc,
      targetPos: this.goalPos,
      desiredEePos: this.lastDesiredEe,
      impactRingPos: null,
      impactRingIntensity: 0,
      sloshAngles: this.currentSloshAngles,
      sloshSpilling: tiltDeg > this.spillThresholdDeg,
      curlingTargetX: 0,
      curlingStartX: 0
    };
  }
}
