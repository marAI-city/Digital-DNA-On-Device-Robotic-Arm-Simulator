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
 * Scenario 1 (Main): Ballistic Baseball Interception & Soft Catch
 * Hidden disturbances: lateral Magnus spin acceleration (a_spin), crosswind drag, high restitution.
 */
export class BaseballCatchScenario implements BaseScenario {
  public readonly id = 'baseball' as const;
  public readonly name = 'Ballistic Baseball Interception & Soft Catch';
  public readonly maxDurationS = 1.15;

  private disturbance!: DisturbanceParams;
  private trialIndex = 1;
  private ballBodyId = -1;
  private ballQposAdr = -1;
  private ballDofAdr = -1;

  private launchPos: [number, number, number] = [2.42, 0.0, 0.86];
  private launchVel: [number, number, number] = [-3.45, 0.0, 2.35];
  private interceptPlaneX = 0.58;

  private actualArc: [number, number, number][] = [];
  private predictedArc: [number, number, number][] = [];
  private lastDesiredEe: [number, number, number] = [0.58, 0.0, 0.72];

  private minInterceptDistM = Infinity;
  private interceptCaptured = false;
  private interceptBallPos: [number, number, number] = [0.58, 0.0, 0.72];
  private interceptEePos: [number, number, number] = [0.58, 0.0, 0.72];
  private interceptTimeS = 0.53;
  private preContactBallPos: [number, number, number] = [0.58, 0.0, 0.72];
  private preContactTimeS = 0.53;
  private contactDetected = false;
  private softCatchPeakImpactN = 0;
  private impactRingPos: [number, number, number] | null = null;
  private impactRingIntensity = 0;

  private lastDiscrepancy: PhysicalDiscrepancy = {
    scenario: 'baseball',
    trialIndex: 1,
    taskErrorCm: 0
  };

  reset(engine: MujocoEngine, seed: number, disturbance: DisturbanceParams, trialIndex: number): void {
    this.disturbance = { ...disturbance };
    this.trialIndex = trialIndex;

    const xml = buildScenarioMjcf({ scenario: 'baseball', disturbance: this.disturbance });
    engine.loadXml(xml, 'baseball.xml');

    // Ready catch posture facing +X around (0.58, 0.0, 0.72) with 12-DoF hand open wide
    engine.setArmQpos([0.0, 0.34, 1.38, -0.15, 0.0, 0.0]);
    engine.setHandQpos([-0.15, -0.22, -0.10, -0.24, -0.12, -0.06, -0.24, -0.12, -0.06, -0.24, -0.12, -0.06]);

    this.ballBodyId = engine.getBodyId('baseball');
    this.ballQposAdr = engine.getJointQposAdr('baseball_free');
    this.ballDofAdr = engine.getJointDofAdr('baseball_free');

    // Deterministic minor launch jitter based on seed
    const rng = new SeededRNG(seed * 977 + 17);
    const jitterY = rng.range(-0.025, 0.025);
    const jitterZ = rng.range(-0.02, 0.02);
    const vx = -3.45 + rng.range(-0.08, 0.08);
    const tNom = (this.interceptPlaneX - 2.42) / vx; // ~0.533 s
    const targetZ = 0.72 + jitterZ;
    const vz = (targetZ - 0.86 + 0.5 * 9.81 * tNom * tNom) / tNom;

    this.launchPos = [2.42, jitterY, 0.86];
    this.launchVel = [vx, 0.0, vz];

    if (engine.data && this.ballQposAdr >= 0 && this.ballDofAdr >= 0) {
      engine.data.qpos[this.ballQposAdr] = this.launchPos[0];
      engine.data.qpos[this.ballQposAdr + 1] = this.launchPos[1];
      engine.data.qpos[this.ballQposAdr + 2] = this.launchPos[2];
      engine.data.qpos[this.ballQposAdr + 3] = 1;
      engine.data.qpos[this.ballQposAdr + 4] = 0;
      engine.data.qpos[this.ballQposAdr + 5] = 0;
      engine.data.qpos[this.ballQposAdr + 6] = 0;

      engine.data.qvel[this.ballDofAdr] = this.launchVel[0];
      engine.data.qvel[this.ballDofAdr + 1] = this.launchVel[1];
      engine.data.qvel[this.ballDofAdr + 2] = this.launchVel[2];
    }

    engine.forward();
    engine.resetMetrics();

    this.actualArc = [[...this.launchPos]];
    this.predictedArc = [];
    this.minInterceptDistM = Infinity;
    this.interceptCaptured = false;
    this.contactDetected = false;
    this.softCatchPeakImpactN = 0;
    this.impactRingPos = null;
    this.impactRingIntensity = 0;
    this.interceptTimeS = tNom;
    this.preContactBallPos = [...this.launchPos];
    this.preContactTimeS = 0;
    this.lastDesiredEe = engine.getEndEffectorPos();
  }

  private getBallPos(engine: MujocoEngine): [number, number, number] {
    if (!engine.data || this.ballQposAdr < 0) return [0, 0, 0];
    return [
      engine.data.qpos[this.ballQposAdr],
      engine.data.qpos[this.ballQposAdr + 1],
      engine.data.qpos[this.ballQposAdr + 2]
    ];
  }

  private getBallVel(engine: MujocoEngine): [number, number, number] {
    if (!engine.data || this.ballDofAdr < 0) return [0, 0, 0];
    return [
      engine.data.qvel[this.ballDofAdr],
      engine.data.qvel[this.ballDofAdr + 1],
      engine.data.qvel[this.ballDofAdr + 2]
    ];
  }

  getObservation(engine: MujocoEngine): AgentObservation {
    const { q, qd, qfrcBias } = engine.getArmState();
    const { handQ, handQd, handQfrcBias } = engine.getHandState();
    const eePos = engine.getEndEffectorPos();
    const eeMat = engine.getEndEffectorMat();
    const { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
    const ballPos = this.getBallPos(engine);
    const ballVel = this.getBallVel(engine);

    const remainingX = Math.max(0, ballPos[0] - this.interceptPlaneX);
    const speedX = Math.max(0.5, -ballVel[0]);
    const timeToIntercept = this.interceptCaptured ? 0 : remainingX / speedX;

    return {
      scenario: 'baseball',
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
      objectPos: ballPos,
      objectVel: ballVel,
      targetPos: [this.interceptPlaneX, this.launchPos[1], 0.72],
      sloshAngles: [0, 0],
      sloshAngVels: [0, 0],
      impactForceN: this.softCatchPeakImpactN,
      phase: Math.min(1, engine.metrics.simTime / Math.max(0.2, this.interceptTimeS)),
      extra: {
        launchX: this.launchPos[0],
        launchY: this.launchPos[1],
        launchZ: this.launchPos[2],
        launchVx: this.launchVel[0],
        launchVy: this.launchVel[1],
        launchVz: this.launchVel[2],
        interceptPlaneX: this.interceptPlaneX,
        timeToIntercept,
        contactDetected: this.contactDetected ? 1 : 0
      }
    };
  }

  beforeStep(engine: MujocoEngine, action: AgentAction): void {
    engine.clearExternalForces();
    engine.setArmTorques(action.torques);
    engine.setHandTorques(action.handTorques);

    // Apply hidden Magnus lateral spin acceleration + quadratic crosswind drag on the flying ball
    if (this.ballBodyId >= 0 && !this.contactDetected) {
      const ballMass = 0.145;
      const bVel = this.getBallVel(engine);
      const bPos = this.getBallPos(engine);
      if (bPos[2] > 0.06) {
        const fyMagnus = ballMass * this.disturbance.spinAccelY;
        const fyDrag = -ballMass * this.disturbance.windDrag * bVel[1] * Math.abs(bVel[1]);
        engine.addBodyWorldForce(this.ballBodyId, 0, fyMagnus + fyDrag, 0);
      }
    }

    if (action.desiredEePos) {
      this.lastDesiredEe = action.desiredEePos;
    }

    // Build predicted trajectory arc for visualization (from launch to intercept plane)
    if (this.predictedArc.length === 0 && action.predictedTargetPos) {
      const tFlight = Math.max(0.25, (this.interceptPlaneX - this.launchPos[0]) / this.launchVel[0]);
      const estSpin =
        (2 * (action.predictedTargetPos[1] - this.launchPos[1] - this.launchVel[1] * tFlight)) /
        (tFlight * tFlight);
      const samples = 24;
      for (let i = 0; i <= samples; i++) {
        const t = (tFlight * i) / samples;
        const px = this.launchPos[0] + this.launchVel[0] * t;
        const py = this.launchPos[1] + this.launchVel[1] * t + 0.5 * estSpin * t * t;
        const pz = this.launchPos[2] + this.launchVel[2] * t - 0.5 * 9.81 * t * t;
        this.predictedArc.push([px, py, Math.max(0.04, pz)]);
      }
    }
  }

  afterStep(engine: MujocoEngine, _action: AgentAction): void {
    const ballPos = this.getBallPos(engine);
    const ballVel = this.getBallVel(engine);
    const eePos = engine.getEndEffectorPos();
    const { eeVel } = engine.getEndEffectorJacobian();

    if (engine.metrics.stepCount % 4 === 0 && this.actualArc.length < 180) {
      this.actualArc.push([ballPos[0], ballPos[1], ballPos[2]]);
    }

    const dist = Math.hypot(
      ballPos[0] - eePos[0],
      ballPos[1] - eePos[1],
      ballPos[2] - eePos[2]
    );
    if (dist < this.minInterceptDistM) {
      this.minInterceptDistM = dist;
    }

    // Track latest uncorrupted free-flight sample (strictly before any paddle/hand contact!)
    if (
      !this.contactDetected &&
      ballVel[0] < -2.2 &&
      ballPos[0] >= this.interceptPlaneX + 0.10 &&
      ballPos[2] > 0.12
    ) {
      this.preContactBallPos = [...ballPos];
      this.preContactTimeS = engine.metrics.simTime;
    }

    // Detect paddle/hand-ball contact or soft-catch absorption
    const paddleRadius = 0.13;
    const radialErr = Math.hypot(ballPos[1] - eePos[1], ballPos[2] - eePos[2]);
    const axialGap = Math.abs(ballPos[0] - eePos[0]);
    const mujocoHit = engine.metrics.currentImpactN > 2.5 && ballPos[0] < 0.85 && ballPos[2] > 0.25;

    if (!this.contactDetected && ((axialGap < 0.095 && radialErr < paddleRadius) || mujocoHit)) {
      this.contactDetected = true;
      // Relative impact speed along X determines impact force & bounce!
      const relVx = Math.max(0.25, Math.abs(ballVel[0] - eeVel[0]));
      const contactDt = 0.012;
      const restitutionEff =
        eeVel[0] < -0.30
          ? Math.max(0.08, this.disturbance.ballRestitution * 0.28)
          : this.disturbance.ballRestitution;
      const impulse = 0.145 * (1 + restitutionEff) * relVx;
      const peakN = impulse / contactDt;
      this.softCatchPeakImpactN = Math.max(this.softCatchPeakImpactN, peakN, engine.metrics.currentImpactN);
      this.impactRingPos = [...eePos];
      this.impactRingIntensity = Math.min(1.0, peakN / 90);

      // Soft catch absorbs rebound velocity cleanly when 12-DoF hand retracts & closes around the ball
      if (engine.data && this.ballDofAdr >= 0) {
        if (eeVel[0] < -0.30 && radialErr < 0.11) {
          engine.data.qvel[this.ballDofAdr] = eeVel[0] * 0.30;
          engine.data.qvel[this.ballDofAdr + 1] *= 0.20;
          engine.data.qvel[this.ballDofAdr + 2] *= 0.20;
        } else {
          engine.data.qvel[this.ballDofAdr] = Math.abs(ballVel[0]) * this.disturbance.ballRestitution * 0.72;
        }
      }
    }

    // Record exact intercept crossing at x <= interceptPlaneX (or at first hand/paddle contact)
    if (!this.interceptCaptured && (ballPos[0] <= this.interceptPlaneX + 0.04 || this.contactDetected)) {
      this.interceptCaptured = true;
      this.interceptBallPos = [...ballPos];
      this.interceptEePos = [...eePos];
      this.interceptTimeS = Math.max(0.15, engine.metrics.simTime);
    }

    if (this.impactRingIntensity > 0) {
      this.impactRingIntensity = Math.max(0, this.impactRingIntensity - engine.dt * 1.4);
    }
  }

  isDone(engine: MujocoEngine): boolean {
    return engine.metrics.simTime >= this.maxDurationS;
  }

  evaluateTrial(engine: MujocoEngine): ScenarioEvaluation {
    // Task error: lateral+vertical miss distance at intercept plane (cm)
    const errY = this.interceptBallPos[1] - this.interceptEePos[1];
    const errZ = this.interceptBallPos[2] - this.interceptEePos[2];
    const planeErrM = this.interceptCaptured ? Math.hypot(errY, errZ) : this.minInterceptDistM;
    const taskErrorCm = Number((planeErrM * 100).toFixed(2));

    // Identify true lateral acceleration from uncorrupted pre-contact free-flight deviation (1-shot physics hint!)
    const t = Math.max(0.2, this.preContactTimeS > 0.2 ? this.preContactTimeS : this.interceptTimeS);
    const refPos = this.preContactTimeS > 0.2 ? this.preContactBallPos : this.interceptBallPos;
    const dyObs = refPos[1] - this.launchPos[1] - this.launchVel[1] * t;
    const observedSpinAccelY = Number(((2 * dyObs) / (t * t)).toFixed(3));

    const peakImpactN = Number(
      Math.max(this.softCatchPeakImpactN, engine.metrics.peakImpactN).toFixed(2)
    );

    this.lastDiscrepancy = {
      scenario: 'baseball',
      trialIndex: this.trialIndex,
      taskErrorCm,
      observedSpinAccelY,
      peakImpactForceN: peakImpactN,
      lateralErrorM: Number(errY.toFixed(4))
    };

    const success = taskErrorCm <= 9.5 && (this.contactDetected || planeErrM < 0.095);
    return {
      taskErrorCm,
      peakImpactN,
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
      spinAccelY: this.disturbance.spinAccelY,
      payloadMassKg: 0.145,
      sloshFreqHz: 0,
      frictionMu: 0,
      softCatchDamping: Number((0.45 + 0.55 * this.disturbance.ballRestitution).toFixed(2))
    };
  }

  getRenderOverlay(_predictedTarget?: [number, number, number]): RenderTelemetryOverlay {
    return {
      predictedArc: this.predictedArc,
      actualArc: this.actualArc,
      targetPos: this.interceptBallPos,
      desiredEePos: this.lastDesiredEe,
      impactRingPos: this.impactRingPos,
      impactRingIntensity: this.impactRingIntensity,
      sloshAngles: [0, 0],
      sloshSpilling: false,
      curlingTargetX: 0,
      curlingStartX: 0
    };
  }
}
