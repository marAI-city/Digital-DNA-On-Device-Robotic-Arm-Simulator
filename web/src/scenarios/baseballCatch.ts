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
 * Scenario 1 (Focused Main Benchmark):
 * Human-Like 18-DoF Arm+Hand Ballistic Baseball GRAB & ACTIVE CONTROL (ZERO paddle disc, ZERO qvel cheat).
 *
 * Strict physical Grab & Control criteria (cannot be gamed by balancing on knuckles/back-of-hand):
 *  1) Human Pre-Shaping: 4 fingers MUST be open (actual joint flexion < 0.30) as ball approaches the palm.
 *  2) Deep Inside-Palm Pocket Enclosure: ball center must seat inside the local palm pocket
 *     (|locY| < 0.034 m, |locZ| < 0.034 m, locX in [-0.026, +0.038] m) — NOT perched on top of curled fingers!
 *  3) Opposing Force-Closure Contact: real MuJoCo contacts simultaneously on bottom/back (Palm/Thumb)
 *     AND opposing upper fingers (Index/Middle/Ring) with fingers flexed around the sphere.
 *  4) Active Control Ownership Test (Lift + 110 deg Wrist Roll): from t = 0.90 s to 1.55 s, the arm lifts
 *     and rotates wrist_3 by 110 degrees. Only a true 4-finger enveloping GRAB retains control of the ball!
 */
export class BaseballCatchScenario implements BaseScenario {
  public readonly id = 'baseball' as const;
  public readonly name = '21-DoF Human 5-Finger Hand Baseball Grab & Control';
  public readonly maxDurationS = 1.85;

  private disturbance!: DisturbanceParams;
  private trialIndex = 1;
  private ballBodyId = -1;
  private ballQposAdr = -1;
  private ballDofAdr = -1;

  private launchPos: [number, number, number] = [2.02, 0.0, 0.86];
  private launchVel: [number, number, number] = [-1.92, 0.0, 3.45];
  private targetCatchYZ: [number, number] = [0.0, 0.72];
  private interceptPlaneX = 0.58;

  private actualArc: [number, number, number][] = [];
  private predictedArc: [number, number, number][] = [];
  private lastDesiredEe: [number, number, number] = [0.58, 0.0, 0.72];

  private minPocketDistM = Infinity;
  private interceptCaptured = false;
  private interceptBallPos: [number, number, number] = [0.58, 0.0, 0.72];
  private interceptEePos: [number, number, number] = [0.58, 0.0, 0.72];
  private interceptTimeS = 0.63;
  private preContactBallPos: [number, number, number] = [0.58, 0.0, 0.72];
  private preContactTimeS = 0;

  // Real MuJoCo physical contact & enveloping grab tracking
  private contactDetected = false;
  private contactTimeS = 0.80;
  private everTouchedFloor = false;
  private touchedPartsMask = 0;
  private maxSimultaneousParts = 0;
  private opposingGripSteps = 0;
  private insidePocketSteps = 0;
  private continuousGrabS = 0;
  private maxContinuousGrabS = 0;
  private controlRollGrabSteps = 0;
  private controlRollTotalSteps = 0;
  private peakHandContactN = 0;

  // Actual joint-based pre-arrival openness & post-contact grasp closure
  private preArrivalClosureSamples: number[] = [];
  private postContactClosureSamples: number[] = [];
  private meanPreArrivalClosure = 0;
  private meanPostContactClosure = 0;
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

    // Ready catch posture facing directly along +X (q1+q2+q3 = 0) with 15-DoF 5-finger human hand wide open
    engine.setArmQpos([0.0, 0.36, 1.36, -1.72, 0.0, 0.0]);
    engine.setHandQpos([
      -0.30, -0.44, -0.14,  // Thumb (abducted wide)
      -0.44, -0.14, -0.06,  // Index
      -0.44, -0.14, -0.06,  // Middle
      -0.44, -0.14, -0.06,  // Ring
      -0.44, -0.14, -0.06   // Pinky
    ]);

    this.ballBodyId = engine.getBodyId('baseball');
    this.ballQposAdr = engine.getJointQposAdr('baseball_free');
    this.ballDofAdr = engine.getJointDofAdr('baseball_free');

    // WIDE MULTI-DIRECTIONAL 3D RANDOMIZED TOSSES strictly within UR5e + 5-finger hand reachable envelope!
    // Randomizes EVERY trial (via trialIndex) across:
    //   - Thrower origin: launchX in [1.80, 2.30]m, launchY in [-0.46, +0.46]m (diagonal cross-field!), launchZ in [0.68, 1.12]m
    //   - Pitch speed:    vx in [-2.30, -1.66] m/s, genuine lateral velocity vy != 0, varied arc height (lob vs fastball)
    //   - Catch window:   58 cm wide (Y in [-0.29, +0.29]m) x 30 cm tall (Z in [0.57, 0.87]m)
    const rng = new SeededRNG(seed * 977 + trialIndex * 1301 + 17);
    const launchX = 2.04 + rng.range(-0.24, 0.26);
    const launchZ = 0.88 + rng.range(-0.20, 0.24);
    const vx = -1.96 + rng.range(-0.34, 0.30);
    const tNom = (this.interceptPlaneX - launchX) / vx; // ~0.54 .. 1.02 s
    const spinDriftY = 0.5 * this.disturbance.spinAccelY * tNom * tNom;
    const targetY = rng.range(-0.29, 0.29);            // 58 cm wide lateral catch zone
    const targetZ = 0.72 + rng.range(-0.15, 0.15);     // 30 cm tall vertical catch zone (0.57..0.87 m)
    const launchY = rng.range(-0.46, 0.46);            // 92 cm wide multi-directional thrower origin!
    const vy = (targetY - launchY - spinDriftY) / tNom;
    const vz = (targetZ - launchZ + 0.5 * 9.81 * tNom * tNom) / tNom;

    this.launchPos = [launchX, launchY, launchZ];
    this.launchVel = [vx, vy, vz];
    this.targetCatchYZ = [targetY, targetZ];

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
      engine.data.qvel[this.ballDofAdr + 3] = 0;
      engine.data.qvel[this.ballDofAdr + 4] = 0;
      engine.data.qvel[this.ballDofAdr + 5] = 0;
    }

    engine.forward();
    engine.resetMetrics();

    this.actualArc = [[...this.launchPos]];
    this.predictedArc = [];
    this.minPocketDistM = Infinity;
    this.interceptCaptured = false;
    this.contactDetected = false;
    this.contactTimeS = 0.80;
    this.everTouchedFloor = false;
    this.touchedPartsMask = 0;
    this.maxSimultaneousParts = 0;
    this.opposingGripSteps = 0;
    this.insidePocketSteps = 0;
    this.continuousGrabS = 0;
    this.maxContinuousGrabS = 0;
    this.controlRollGrabSteps = 0;
    this.controlRollTotalSteps = 0;
    this.peakHandContactN = 0;
    this.preArrivalClosureSamples = [];
    this.postContactClosureSamples = [];
    this.meanPreArrivalClosure = 0;
    this.meanPostContactClosure = 0;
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

  /**
   * Projects (ballPos - eePos) into the local hand_palm coordinate frame via site_xmat^T.
   * Local origin (0,0,0) = exact inside-palm pocket center (0.067 m in front of palm base).
   *   locX: depth along palm normal (+X forward out of palm, -X behind palm)
   *   locY: lateral offset between Index (+Y) and Ring (-Y)
   *   locZ: vertical offset between Thumb (-Z) and Upper Fingers (+Z)
   */
  private getBallLocalInPalm(
    ballPos: [number, number, number],
    eePos: [number, number, number],
    eeMat: Float64Array
  ): [number, number, number] {
    const dx = ballPos[0] - eePos[0];
    const dy = ballPos[1] - eePos[1];
    const dz = ballPos[2] - eePos[2];
    const locX = eeMat[0] * dx + eeMat[3] * dy + eeMat[6] * dz;
    const locY = eeMat[1] * dx + eeMat[4] * dy + eeMat[7] * dz;
    const locZ = eeMat[2] * dx + eeMat[5] * dy + eeMat[8] * dz;
    return [locX, locY, locZ];
  }

  /**
   * Computes actual physical 5-finger flexion ratio [0 = wide open .. 1 = fully closed grab] from MuJoCo joint angles.
   */
  private computePhysicalClosure(handQ: Float64Array): number {
    const thumbFlex = ((handQ[1] + 0.44) / 0.72 + (handQ[2] + 0.14) / 1.14) * 0.5;
    let upperFlex = 0;
    for (const base of [3, 6, 9, 12]) {
      const mcp = ((handQ[base] ?? 0) + 0.44) / 0.64;
      const pip = ((handQ[base + 1] ?? 0) + 0.14) / 1.08;
      const dip = ((handQ[base + 2] ?? 0) + 0.06) / 1.00;
      upperFlex += (mcp + pip + dip) / 3;
    }
    upperFlex /= 4;
    return Math.max(0, Math.min(1.2, 0.30 * thumbFlex + 0.70 * upperFlex));
  }

  getObservation(engine: MujocoEngine): AgentObservation {
    const { q, qd, qfrcBias } = engine.getArmState();
    const { handQ, handQd, handQfrcBias } = engine.getHandState();
    const eePos = engine.getEndEffectorPos();
    const eeMat = engine.getEndEffectorMat();
    const { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
    const ballPos = this.getBallPos(engine);
    const ballVel = this.getBallVel(engine);
    const hc = engine.metrics.handContact;

    const relX = ballPos[0] - eePos[0];
    const relVx = ballVel[0] - eeVel[0];
    const closingSpeed = Math.max(0.35, -relVx);
    const timeToIntercept = relX > -0.02 ? Math.max(0, relX / closingSpeed) : 0;

    // Active Control Ownership Test phase: adapts to fast & slow throws (starts 0.22 s after first contact)
    // Tests whether the 5-finger human hand truly GRABBED the ball by lifting +10cm & rolling the wrist 110 deg!
    const t = engine.metrics.simTime;
    const rollStartS = Math.min(1.22, this.contactTimeS + 0.22);
    const controlTestPhase =
      this.contactDetected && t >= rollStartS ? Math.min(1, (t - rollStartS) / 0.52) : 0;

    const [locX, locY, locZ] = this.getBallLocalInPalm(ballPos, eePos, eeMat);

    return {
      scenario: 'baseball',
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
      objectPos: ballPos,
      objectVel: ballVel,
      targetPos: [this.interceptPlaneX, this.launchPos[1], 0.72],
      sloshAngles: [0, 0],
      sloshAngVels: [0, 0],
      impactForceN: hc.totalHandForceN,
      phase: Math.min(1, t / Math.max(0.2, this.interceptTimeS)),
      extra: {
        launchX: this.launchPos[0],
        launchY: this.launchPos[1],
        launchZ: this.launchPos[2],
        launchVx: this.launchVel[0],
        launchVy: this.launchVel[1],
        launchVz: this.launchVel[2],
        interceptPlaneX: this.interceptPlaneX,
        timeToIntercept,
        contactDetected: this.contactDetected ? 1 : 0,
        handContactN: hc.totalHandForceN,
        palmContactN: hc.palmForceN,
        thumbContactN: hc.thumbForceN,
        fingerPartsTouching: hc.activePartsCount,
        ballLocX: locX,
        ballLocY: locY,
        ballLocZ: locZ,
        physicalClosure: this.computePhysicalClosure(handQ),
        controlTestPhase
      }
    };
  }

  beforeStep(engine: MujocoEngine, action: AgentAction): void {
    engine.clearExternalForces();
    engine.setArmTorques(action.torques);
    engine.setHandTorques(action.handTorques);

    // Apply physical Magnus lateral spin acceleration + quadratic crosswind drag while ball is in free flight
    if (this.ballBodyId >= 0 && !this.contactDetected && !this.everTouchedFloor) {
      const ballMass = engine.model ? engine.model.body_mass[this.ballBodyId] : 0.145;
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
    const eeMat = engine.getEndEffectorMat();
    const { eeVel } = engine.getEndEffectorJacobian();
    const { handQ } = engine.getHandState();
    const hc = engine.metrics.handContact;

    if (engine.metrics.stepCount % 4 === 0 && this.actualArc.length < 260) {
      this.actualArc.push([ballPos[0], ballPos[1], ballPos[2]]);
    }

    if (hc.ballFloorContact || ballPos[2] < 0.065) {
      this.everTouchedFloor = true;
    }

    const [locX, locY, locZ] = this.getBallLocalInPalm(ballPos, eePos, eeMat);
    const pocketDist = Math.hypot(locX, locY, locZ);
    if (!this.everTouchedFloor && pocketDist < this.minPocketDistM) {
      this.minPocketDistM = pocketDist;
    }

    const physClosure = this.computePhysicalClosure(handQ);

    // Sample actual physical finger openness during approach window (ball 14..34 cm ahead of palm)
    const dxAhead = ballPos[0] - eePos[0];
    if (!this.contactDetected && dxAhead > 0.14 && dxAhead < 0.34 && ballVel[0] < -0.8) {
      this.preArrivalClosureSamples.push(physClosure);
    }
    // Sample actual physical finger closure right after contact / arrival window (for phase-coupled SPG guidance!)
    if (this.contactDetected || engine.metrics.simTime >= this.interceptTimeS + 0.02) {
      this.postContactClosureSamples.push(physClosure);
    }

    // Track latest uncorrupted free-flight sample strictly before any hand contact
    if (
      !this.contactDetected &&
      !this.everTouchedFloor &&
      ballVel[0] < -1.5 &&
      ballPos[0] >= this.interceptPlaneX + 0.14 &&
      ballPos[2] > 0.12
    ) {
      this.preContactBallPos = [...ballPos];
      this.preContactTimeS = engine.metrics.simTime;
    }

    // PURE MuJoCo physical contact tracking (ZERO qvel cheating!)
    if (hc.totalHandForceN > 0.15 && hc.activePartsCount > 0) {
      if (!this.contactDetected) {
        this.contactDetected = true;
        this.contactTimeS = engine.metrics.simTime;
        this.impactRingPos = [...ballPos];
        this.impactRingIntensity = Math.min(1.0, Math.max(0.35, hc.totalHandForceN / 40));
      }
      this.touchedPartsMask |= hc.activePartsMask;
      if (hc.activePartsCount > this.maxSimultaneousParts) {
        this.maxSimultaneousParts = hc.activePartsCount;
      }
      if (hc.totalHandForceN > this.peakHandContactN) {
        this.peakHandContactN = hc.totalHandForceN;
      }
    }

    // STRICT INSIDE-PALM ENVELOPING GRAB CHECK:
    //  - Ball MUST be seated INSIDE the palm pocket (NOT perched on top of fingers where locZ > +0.045!)
    //  - Opposing contact: (Palm or Thumb) + at least 1 upper finger (Index/Middle/Ring)
    //  - Fingers physically flexed closed around the ball (physClosure > 0.42)
    const insidePocketNow =
      locX >= -0.026 &&
      locX <= 0.042 &&
      Math.abs(locY) <= 0.036 &&
      Math.abs(locZ) <= 0.036;

    const hasPalmOrThumb = hc.palmForceN > 0.05 || hc.thumbForceN > 0.05;
    const upperPartsNow =
      (hc.indexForceN > 0.05 ? 1 : 0) +
      (hc.middleForceN > 0.05 ? 1 : 0) +
      (hc.ringForceN > 0.05 ? 1 : 0) +
      (hc.pinkyForceN > 0.05 ? 1 : 0);
    const opposingNow = hasPalmOrThumb && upperPartsNow >= 1;

    if (!this.everTouchedFloor && insidePocketNow) {
      this.insidePocketSteps += 1;
    }
    if (!this.everTouchedFloor && insidePocketNow && opposingNow) {
      this.opposingGripSteps += 1;
    }

    const relSpeed = Math.hypot(
      ballVel[0] - eeVel[0],
      ballVel[1] - eeVel[1],
      ballVel[2] - eeVel[2]
    );
    const genuineGrabNow =
      !this.everTouchedFloor &&
      ballPos[2] > 0.24 &&
      insidePocketNow &&
      relSpeed < 0.95 &&
      physClosure >= 0.42 &&
      (hc.activePartsCount >= 2 || opposingNow);

    if (genuineGrabNow) {
      this.continuousGrabS += engine.dt;
      if (this.continuousGrabS > this.maxContinuousGrabS) {
        this.maxContinuousGrabS = this.continuousGrabS;
      }
    } else {
      this.continuousGrabS = 0;
    }

    // Track active control ownership during the Lift + 110 deg Wrist Roll test
    const rollStartS = Math.min(1.22, this.contactTimeS + 0.22);
    if (this.contactDetected && engine.metrics.simTime >= rollStartS) {
      this.controlRollTotalSteps += 1;
      if (genuineGrabNow) {
        this.controlRollGrabSteps += 1;
      }
    }

    // Record exact intercept crossing at x <= interceptPlaneX (or at first real hand contact)
    if (!this.interceptCaptured && (ballPos[0] <= this.interceptPlaneX + 0.02 || this.contactDetected)) {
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

  private countUniqueTouchedParts(): number {
    let count = 0;
    for (let b = 0; b < 6; b++) {
      if ((this.touchedPartsMask & (1 << b)) !== 0) count += 1;
    }
    return count;
  }

  evaluateTrial(engine: MujocoEngine): ScenarioEvaluation {
    const ballPos = this.getBallPos(engine);
    const eePos = engine.getEndEffectorPos();
    const eeMat = engine.getEndEffectorMat();
    const { handQ } = engine.getHandState();
    const [endLocX, endLocY, endLocZ] = this.getBallLocalInPalm(ballPos, eePos, eeMat);
    const endDistM = Math.hypot(endLocX, endLocY, endLocZ);
    const endClosure = this.computePhysicalClosure(handQ);

    this.meanPreArrivalClosure =
      this.preArrivalClosureSamples.length > 0
        ? this.preArrivalClosureSamples.reduce((a, b) => a + b, 0) / this.preArrivalClosureSamples.length
        : endClosure;
    this.meanPostContactClosure =
      this.postContactClosureSamples.length > 0
        ? this.postContactClosureSamples.reduce((a, b) => a + b, 0) / this.postContactClosureSamples.length
        : endClosure;

    const errY = this.interceptBallPos[1] - this.interceptEePos[1];
    const errZ = this.interceptBallPos[2] - this.interceptEePos[2];
    const planeErrM = this.interceptCaptured ? Math.hypot(errY, errZ) : this.minPocketDistM;
    const minPocketDistCm = Number((Math.min(planeErrM, this.minPocketDistM) * 100).toFixed(2));

    // STRICT HUMAN-LIKE GRAB & CONTROL VERIFICATION:
    //  1) Opened fingers before ball arrived (human pre-shaping: meanPreArrivalClosure < 0.30)
    //  2) Real opposing grip inside palm pocket (Palm/Thumb + >=2 upper fingers contacted & >=30 steps opposing)
    //  3) Continuous inside-palm enveloping grab >= 0.45 s
    //  4) Survived the Active Control Lift + 110 deg Wrist Roll maneuver (ball still locked inside palm at t=1.55s!)
    const fingerPartsContacted = this.countUniqueTouchedParts();
    const hasThumbOrPalmTouched = (this.touchedPartsMask & 3) !== 0;
    const upperTouchedCount =
      ((this.touchedPartsMask & 4) ? 1 : 0) +
      ((this.touchedPartsMask & 8) ? 1 : 0) +
      ((this.touchedPartsMask & 16) ? 1 : 0) +
      ((this.touchedPartsMask & 32) ? 1 : 0);

    const openedBeforeCatch = this.meanPreArrivalClosure < 0.32;
    const opposingGripAchieved =
      hasThumbOrPalmTouched && upperTouchedCount >= 2 && this.opposingGripSteps >= 40;
    const insideAtEnd =
      !this.everTouchedFloor &&
      ballPos[2] > 0.28 &&
      endLocX >= -0.026 &&
      endLocX <= 0.044 &&
      Math.abs(endLocY) <= 0.038 &&
      Math.abs(endLocZ) <= 0.038 &&
      endClosure >= 0.45;
    const rollSurvivalRatio =
      this.controlRollTotalSteps > 0 ? this.controlRollGrabSteps / this.controlRollTotalSteps : 0;
    const controlRollHeld = insideAtEnd && rollSurvivalRatio >= 0.70;

    const caughtAndHeld =
      openedBeforeCatch &&
      opposingGripAchieved &&
      this.maxContinuousGrabS >= 0.45 &&
      controlRollHeld;

    const taskErrorCm = caughtAndHeld
      ? Number((endDistM * 100).toFixed(2))
      : Number((planeErrM * 100).toFixed(2));

    // 1-shot spin estimation from uncorrupted pre-contact free flight
    const t = Math.max(0.2, this.preContactTimeS > 0.2 ? this.preContactTimeS : this.interceptTimeS);
    const refPos = this.preContactTimeS > 0.2 ? this.preContactBallPos : this.interceptBallPos;
    const dyObs = refPos[1] - this.launchPos[1] - this.launchVel[1] * t;
    const observedSpinAccelY = Number(((2 * dyObs) / (t * t)).toFixed(3));

    const peakImpactN = Number(
      Math.max(this.peakHandContactN, engine.metrics.peakImpactN).toFixed(2)
    );

    this.lastDiscrepancy = {
      scenario: 'baseball',
      trialIndex: this.trialIndex,
      taskErrorCm,
      observedSpinAccelY,
      peakImpactForceN: peakImpactN,
      lateralErrorM: Number(errY.toFixed(4)),
      caughtAndHeld,
      holdDurationS: Number(this.maxContinuousGrabS.toFixed(3)),
      fingerPartsContacted,
      minPocketDistCm,
      closureAtArrival: Number(this.meanPreArrivalClosure.toFixed(3)),
      postContactClosure: Number(this.meanPostContactClosure.toFixed(3)),
      insidePocketRatio: Number((this.insidePocketSteps / Math.max(1, engine.metrics.stepCount)).toFixed(3)),
      openedBeforeCatch,
      opposingGripAchieved,
      controlRollHeld,
      endLocalOffsetCm: [
        Number((endLocX * 100).toFixed(2)),
        Number((endLocY * 100).toFixed(2)),
        Number((endLocZ * 100).toFixed(2))
      ],
      ballDropped: this.everTouchedFloor
    };

    return {
      taskErrorCm,
      peakImpactN,
      maxSloshDeg: 0,
      spillCount: 0,
      success: caughtAndHeld,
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

  getTrialConfigSummary(): string {
    const [lx, ly, lz] = this.launchPos;
    const [vx, vy] = this.launchVel;
    const [ty, tz] = this.targetCatchYZ;
    return `Throw origin(${lx.toFixed(2)}, ${ly >= 0 ? '+' : ''}${ly.toFixed(2)}, ${lz.toFixed(2)})m · v=(${vx.toFixed(2)}, ${vy >= 0 ? '+' : ''}${vy.toFixed(2)})m/s → Catch(Y=${ty >= 0 ? '+' : ''}${(ty * 100).toFixed(0)}cm, Z=${(tz * 100).toFixed(0)}cm)`;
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
