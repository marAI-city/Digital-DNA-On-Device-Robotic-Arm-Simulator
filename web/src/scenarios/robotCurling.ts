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
import { SeededRNG } from '../utils/prng';
import type { BaseScenario, ScenarioEvaluation } from './baseScenario';

/**
 * Scenario 3: Unknown-Friction Robot Curling (One-Shot Impulse)
 * A puck sits on a table with hidden surface friction mu in [0.05, 0.60].
 * From measured post-impact velocity v0 and actual sliding distance d,
 * the agent deduces mu_hat = v0^2 / (2 g d) in one shot!
 */
export class RobotCurlingScenario implements BaseScenario {
  public readonly id = 'curling' as const;
  public readonly name = 'Unknown-Friction Robot Curling (One-Shot Impulse)';
  public readonly maxDurationS = 4.2;

  private disturbance!: DisturbanceParams;
  private trialIndex = 1;
  private puckBodyId = -1;
  private puckXQposAdr = -1;
  private puckYQposAdr = -1;
  private puckXDofAdr = -1;
  private puckYDofAdr = -1;

  private readonly puckStartX = 0.62;
  private readonly tableZ = 0.322;
  private readonly puckMassKg = 0.37;
  private targetX = 1.77;

  private strikeOccurred = false;
  private strikeTimeS = 0;
  private measuredLaunchVel = 0;
  private puckStopped = false;
  private stopTimeS = 0;
  private rngJitter = 0;

  private actualArc: [number, number, number][] = [];
  private predictedArc: [number, number, number][] = [];
  private lastDesiredEe: [number, number, number] = [0.46, 0, 0.322];
  private impactRingPos: [number, number, number] | null = null;
  private impactRingIntensity = 0;
  private strikeImpactN = 0;

  private lastDiscrepancy: PhysicalDiscrepancy = {
    scenario: 'curling',
    trialIndex: 1,
    taskErrorCm: 0
  };

  reset(engine: MujocoEngine, seed: number, disturbance: DisturbanceParams, trialIndex: number): void {
    this.disturbance = { ...disturbance };
    this.trialIndex = trialIndex;
    this.targetX = this.puckStartX + this.disturbance.targetDistance;

    const xml = buildScenarioMjcf({ scenario: 'curling', disturbance: this.disturbance });
    engine.loadXml(xml, 'curling.xml');

    // Ready wind-up posture slightly behind the puck with 12-DoF hand poised for precision push/flick
    engine.setArmQpos([0.0, 0.22, 1.88, -0.52, 0.0, 0.0]);
    engine.setHandQpos([0.1, 0.35, 0.30, 0.35, 0.40, 0.25, 0.35, 0.40, 0.25, 0.35, 0.40, 0.25]);

    this.puckBodyId = engine.getBodyId('curling_puck');
    this.puckXQposAdr = engine.getJointQposAdr('puck_x');
    this.puckYQposAdr = engine.getJointQposAdr('puck_y');
    this.puckXDofAdr = engine.getJointDofAdr('puck_x');
    this.puckYDofAdr = engine.getJointDofAdr('puck_y');

    if (engine.data && this.puckXQposAdr >= 0) {
      engine.data.qpos[this.puckXQposAdr] = 0;
      engine.data.qpos[this.puckYQposAdr] = 0;
      engine.data.qvel[this.puckXDofAdr] = 0;
      engine.data.qvel[this.puckYDofAdr] = 0;
    }

    const rng = new SeededRNG(seed * 1301 + 31);
    this.rngJitter = rng.range(-0.012, 0.012);

    engine.forward();
    engine.resetMetrics();

    this.strikeOccurred = false;
    this.strikeTimeS = 0;
    this.measuredLaunchVel = 0;
    this.puckStopped = false;
    this.stopTimeS = 0;
    this.strikeImpactN = 0;
    this.impactRingPos = null;
    this.impactRingIntensity = 0;
    this.actualArc = [[this.puckStartX, 0, this.tableZ]];
    this.predictedArc = [
      [this.puckStartX, 0, this.tableZ + 0.01],
      [this.targetX, 0, this.tableZ + 0.01]
    ];
    this.lastDesiredEe = engine.getEndEffectorPos();
  }

  private getPuckWorldPos(engine: MujocoEngine): [number, number, number] {
    if (!engine.data || this.puckXQposAdr < 0) return [this.puckStartX, 0, this.tableZ];
    return [
      this.puckStartX + engine.data.qpos[this.puckXQposAdr],
      engine.data.qpos[this.puckYQposAdr],
      this.tableZ
    ];
  }

  private getPuckVel(engine: MujocoEngine): [number, number, number] {
    if (!engine.data || this.puckXDofAdr < 0) return [0, 0, 0];
    return [engine.data.qvel[this.puckXDofAdr], engine.data.qvel[this.puckYDofAdr], 0];
  }

  getObservation(engine: MujocoEngine): AgentObservation {
    const { q, qd, qfrcBias } = engine.getArmState();
    const { handQ, handQd, handQfrcBias } = engine.getHandState();
    const eePos = engine.getEndEffectorPos();
    const eeMat = engine.getEndEffectorMat();
    const { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
    const puckPos = this.getPuckWorldPos(engine);
    const puckVel = this.getPuckVel(engine);

    return {
      scenario: 'curling',
      simTime: engine.metrics.simTime,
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
      objectPos: puckPos,
      objectVel: puckVel,
      targetPos: [this.targetX, 0, this.tableZ],
      sloshAngles: [0, 0],
      sloshAngVels: [0, 0],
      impactForceN: this.strikeImpactN,
      phase: this.strikeOccurred ? 1 : Math.min(0.95, engine.metrics.simTime / 0.38),
      extra: {
        puckStartX: this.puckStartX,
        targetDistance: this.disturbance.targetDistance,
        strikeOccurred: this.strikeOccurred ? 1 : 0,
        tableZ: this.tableZ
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

    // Check striker contact with puck during forward swing
    if (!this.strikeOccurred && engine.data && this.puckXDofAdr >= 0) {
      const eePos = engine.getEndEffectorPos();
      const { eeVel } = engine.getEndEffectorJacobian();
      const t = engine.metrics.simTime;
      const reachedPuck = eePos[0] >= this.puckStartX - 0.055 && eeVel[0] > 0.15;
      const fallbackStrike = t >= 0.44;

      if (reachedPuck || fallbackStrike) {
        this.strikeOccurred = true;
        this.strikeTimeS = t;

        // Combine actual arm swing velocity with commanded impulse calibration
        const cmdVel = action.commandedImpulseVel ?? Math.max(0.6, eeVel[0] * 1.45);
        // Physical coupling reflects arm execution precision (e.g., delayed agents have noisy swing velocity)
        const swingRatio = Math.max(0.94, Math.min(1.06, eeVel[0] / Math.max(0.25, cmdVel * 0.48)));
        const v0 = Math.max(0.35, Math.min(5.2, cmdVel * (0.94 + 0.06 * swingRatio) * (1 + this.rngJitter)));

        engine.data.qvel[this.puckXDofAdr] = v0;
        engine.data.qvel[this.puckYDofAdr] = this.rngJitter * 0.12;
        this.measuredLaunchVel = v0;
        this.strikeImpactN = Number(((this.puckMassKg * v0) / 0.015).toFixed(2));
        this.impactRingPos = [this.puckStartX, 0, this.tableZ];
        this.impactRingIntensity = Math.min(1.0, v0 / 3.5);
      }
    }

    // Apply exact Coulomb kinetic friction on the sliding puck: F_f = -mu * m * g * v_hat
    if (this.strikeOccurred && !this.puckStopped && this.puckBodyId >= 0 && engine.data) {
      const vx = engine.data.qvel[this.puckXDofAdr];
      const vy = engine.data.qvel[this.puckYDofAdr];
      const speed = Math.hypot(vx, vy);
      const decel = this.disturbance.frictionMu * 9.81;

      if (speed <= decel * engine.dt * 1.15) {
        engine.data.qvel[this.puckXDofAdr] = 0;
        engine.data.qvel[this.puckYDofAdr] = 0;
        this.puckStopped = true;
        this.stopTimeS = engine.metrics.simTime;
      } else {
        const fMag = this.puckMassKg * decel;
        engine.addBodyWorldForce(this.puckBodyId, -fMag * (vx / speed), -fMag * (vy / speed), 0);
      }

      // Clamp to table boundaries (rails / end stop)
      const worldX = this.puckStartX + engine.data.qpos[this.puckXQposAdr];
      if (worldX >= 2.44) {
        engine.data.qpos[this.puckXQposAdr] = 2.44 - this.puckStartX;
        engine.data.qvel[this.puckXDofAdr] = 0;
        engine.data.qvel[this.puckYDofAdr] = 0;
        this.puckStopped = true;
        this.stopTimeS = engine.metrics.simTime;
      }
    }
  }

  afterStep(engine: MujocoEngine, _action: AgentAction): void {
    const puckPos = this.getPuckWorldPos(engine);
    if (this.strikeOccurred && engine.metrics.stepCount % 5 === 0 && this.actualArc.length < 240) {
      this.actualArc.push([puckPos[0], puckPos[1], puckPos[2] + 0.015]);
    }
    if (this.impactRingIntensity > 0) {
      this.impactRingIntensity = Math.max(0, this.impactRingIntensity - engine.dt * 1.3);
    }
  }

  isDone(engine: MujocoEngine): boolean {
    if (this.puckStopped && engine.metrics.simTime - this.stopTimeS >= 0.35) {
      return true;
    }
    return engine.metrics.simTime >= this.maxDurationS;
  }

  evaluateTrial(engine: MujocoEngine): ScenarioEvaluation {
    const puckPos = this.getPuckWorldPos(engine);
    const errX = puckPos[0] - this.targetX;
    const errY = puckPos[1];
    const distErrM = Math.hypot(errX, errY);
    const taskErrorCm = Number((distErrM * 100).toFixed(2));

    const slideDist = Math.max(0.05, puckPos[0] - this.puckStartX);
    // Exact one-shot friction physics deduction: mu_hat = v0^2 / (2 * g * d)
    // If puck hit the end rail before stopping, use velocity decay kinematics for exact inference.
    let deducedMu = (this.measuredLaunchVel * this.measuredLaunchVel) / (2 * 9.81 * slideDist);
    if (puckPos[0] >= 2.42) {
      // Puck hit end wall with remaining kinetic energy -> use average deceleration during flight
      const dtSlide = Math.max(0.15, (this.stopTimeS || engine.metrics.simTime) - this.strikeTimeS);
      const aEst = Math.max(
        0.04 * 9.81,
        (2 * (this.measuredLaunchVel * dtSlide - slideDist)) / (dtSlide * dtSlide)
      );
      deducedMu = aEst / 9.81;
    }
    deducedMu = Number(Math.max(0.03, Math.min(0.85, deducedMu)).toFixed(4));

    this.lastDiscrepancy = {
      scenario: 'curling',
      trialIndex: this.trialIndex,
      taskErrorCm,
      measuredLaunchVel: Number(this.measuredLaunchVel.toFixed(3)),
      measuredSlideDist: Number(slideDist.toFixed(3)),
      deducedFrictionMu: deducedMu,
      overshootM: Number(errX.toFixed(3))
    };

    const success = taskErrorCm <= 6.5;

    return {
      taskErrorCm,
      peakImpactN: this.strikeImpactN,
      maxSloshDeg: 0,
      spillCount: 0,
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
      payloadMassKg: this.puckMassKg,
      sloshFreqHz: 0,
      frictionMu: this.disturbance.frictionMu,
      softCatchDamping: 0
    };
  }

  getRenderOverlay(_predictedTarget?: [number, number, number]): RenderTelemetryOverlay {
    return {
      predictedArc: this.predictedArc,
      actualArc: this.actualArc,
      targetPos: [this.targetX, 0, this.tableZ],
      desiredEePos: this.lastDesiredEe,
      impactRingPos: this.impactRingPos,
      impactRingIntensity: this.impactRingIntensity,
      sloshAngles: [0, 0],
      sloshSpilling: false,
      curlingTargetX: this.targetX,
      curlingStartX: this.puckStartX
    };
  }
}
