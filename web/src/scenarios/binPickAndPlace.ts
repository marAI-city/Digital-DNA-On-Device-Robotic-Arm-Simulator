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
 * Scenario 2 (Multi-Task Generalization Benchmark):
 * 21-DoF Human 5-Finger Color-Selective Bin Pick-and-Place (Red/Blue Ball Sorting).
 *
 * Inside Source Bin A (left: x=0.56, y=-0.22), 1 target BLUE ball and 2 distractor RED balls
 * are placed at randomized non-overlapping positions each episode.
 * Using the EXACT SAME 21-DoF UR5e Arm + 5-Finger Human Hand and ZERO weld/magnet cheats:
 *   1) Approach & descend over the BLUE ball with fingers open (avoiding RED distractors)
 *   2) Physically GRAB the BLUE ball using real 5-finger MuJoCo contact friction
 *   3) Lift the BLUE ball cleanly over the bin wall (z >= 0.38 m)
 *   4) Transport across to Target Bin B (right: x=0.56, y=+0.24)
 *   5) Open the 5 fingers to RELEASE and DEPOSIT the BLUE ball inside Bin B (while leaving RED balls in Bin A!)
 */
export class BinPickAndPlaceScenario implements BaseScenario {
  public readonly id = 'bin_sorting' as const;
  public readonly name = '21-DoF 5-Finger Color-Selective Bin Pick-and-Place (Blue→Bin B)';
  public readonly maxDurationS = 2.20;

  private disturbance!: DisturbanceParams;
  private trialIndex = 1;

  private blueQposAdr = -1;
  private blueDofAdr = -1;
  private red1QposAdr = -1;
  private red2QposAdr = -1;

  private readonly binSourceCenter: [number, number, number] = [0.56, -0.22, 0.24];
  private readonly binTargetCenter: [number, number, number] = [0.56, 0.24, 0.24];

  private initBluePos: [number, number, number] = [0.56, -0.22, 0.284];
  private initRed1Pos: [number, number, number] = [0.49, -0.16, 0.284];
  private initRed2Pos: [number, number, number] = [0.63, -0.28, 0.284];
  private actualArc: [number, number, number][] = [];
  private lastDesiredEe: [number, number, number] = [0.56, -0.22, 0.46];

  // Real physical pick-and-place progress metrics
  private minDistToBlueM = Infinity;
  private blueContacted = false;
  private touchedPartsMask = 0;
  private maxBlueZ = 0.284;
  private blueLiftedClear = false;
  private minBlueToTargetBinM = Infinity;
  private bluePlacedSteps = 0;
  private peakHandForceN = 0;
  private preGrabClosureSum = 0;
  private preGrabClosureCount = 0;
  private postGrabClosureSum = 0;
  private postGrabClosureCount = 0;
  private impactRingPos: [number, number, number] | null = null;
  private impactRingIntensity = 0;

  private lastDiscrepancy: PhysicalDiscrepancy = {
    scenario: 'bin_sorting',
    trialIndex: 1,
    taskErrorCm: 0
  };

  reset(engine: MujocoEngine, seed: number, disturbance: DisturbanceParams, trialIndex: number): void {
    this.disturbance = { ...disturbance };
    this.trialIndex = trialIndex;

    const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: this.disturbance });
    engine.loadXml(xml, 'bin_sorting.xml');

    // Ready hovering posture above Bin A with 5-finger palm facing DOWNWARD (-Z, q1+q2+q3 = +pi/2) and wide open
    engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0.0, 0.0]);
    engine.setHandQpos([
      -0.30, -0.44, -0.14,
      -0.44, -0.14, -0.06,
      -0.44, -0.14, -0.06,
      -0.44, -0.14, -0.06,
      -0.44, -0.14, -0.06
    ]);

    this.blueQposAdr = engine.getJointQposAdr('blue_ball_free');
    this.blueDofAdr = engine.getJointDofAdr('blue_ball_free');
    this.red1QposAdr = engine.getJointQposAdr('red_ball_1_free');
    this.red2QposAdr = engine.getJointQposAdr('red_ball_2_free');

    // PER-TRIAL FULL-BIN RANDOMIZATION of 1 Blue + 2 Red balls inside Source Bin A!
    // Every single trial (trialIndex) spawns all 3 balls at brand-new non-overlapping locations across Bin A.
    const rng = new SeededRNG(seed * 613 + trialIndex * 997 + 41);
    const blueX = this.binSourceCenter[0] + rng.range(-0.072, 0.072);
    const blueY = this.binSourceCenter[1] + rng.range(-0.072, 0.072);
    const ballZ = this.binSourceCenter[2] + 0.044; // resting cleanly on bin_a_floor (0.24 + 0.006 + 0.037)

    // Place 2 Red distractors randomly across Bin A (>= 11.5 cm clearance from Blue & from each other)
    const placeDistractor = (existing: [number, number][]): [number, number] => {
      for (let attempt = 0; attempt < 60; attempt++) {
        const rx = this.binSourceCenter[0] + rng.range(-0.102, 0.102);
        const ry = this.binSourceCenter[1] + rng.range(-0.102, 0.102);
        const ok = existing.every(([ex, ey]) => Math.hypot(rx - ex, ry - ey) >= 0.115);
        if (ok) return [rx, ry];
      }
      const fx = blueX > this.binSourceCenter[0] ? this.binSourceCenter[0] - 0.10 : this.binSourceCenter[0] + 0.10;
      const fy = blueY > this.binSourceCenter[1] ? this.binSourceCenter[1] - 0.10 : this.binSourceCenter[1] + 0.10;
      return [fx, fy];
    };

    const r1 = placeDistractor([[blueX, blueY]]);
    const r2 = placeDistractor([[blueX, blueY], r1]);

    const setBall = (qAdr: number, x: number, y: number, z: number) => {
      if (!engine.data || qAdr < 0) return;
      engine.data.qpos[qAdr] = x;
      engine.data.qpos[qAdr + 1] = y;
      engine.data.qpos[qAdr + 2] = z;
      engine.data.qpos[qAdr + 3] = 1;
      engine.data.qpos[qAdr + 4] = 0;
      engine.data.qpos[qAdr + 5] = 0;
      engine.data.qpos[qAdr + 6] = 0;
    };

    setBall(this.blueQposAdr, blueX, blueY, ballZ);
    setBall(this.red1QposAdr, r1[0], r1[1], ballZ);
    setBall(this.red2QposAdr, r2[0], r2[1], ballZ);
    this.initBluePos = [blueX, blueY, ballZ];
    this.initRed1Pos = [r1[0], r1[1], ballZ];
    this.initRed2Pos = [r2[0], r2[1], ballZ];

    engine.forward();
    engine.resetMetrics();

    this.actualArc = [[blueX, blueY, ballZ]];
    this.minDistToBlueM = Infinity;
    this.blueContacted = false;
    this.touchedPartsMask = 0;
    this.maxBlueZ = ballZ;
    this.blueLiftedClear = false;
    this.minBlueToTargetBinM = Infinity;
    this.bluePlacedSteps = 0;
    this.peakHandForceN = 0;
    this.preGrabClosureSum = 0;
    this.preGrabClosureCount = 0;
    this.postGrabClosureSum = 0;
    this.postGrabClosureCount = 0;
    this.impactRingPos = null;
    this.impactRingIntensity = 0;
    this.lastDesiredEe = engine.getEndEffectorPos();
  }

  private getBallPos(engine: MujocoEngine, qAdr: number): [number, number, number] {
    if (!engine.data || qAdr < 0) return [0, 0, 0];
    return [engine.data.qpos[qAdr], engine.data.qpos[qAdr + 1], engine.data.qpos[qAdr + 2]];
  }

  private getBlueVel(engine: MujocoEngine): [number, number, number] {
    if (!engine.data || this.blueDofAdr < 0) return [0, 0, 0];
    return [
      engine.data.qvel[this.blueDofAdr],
      engine.data.qvel[this.blueDofAdr + 1],
      engine.data.qvel[this.blueDofAdr + 2]
    ];
  }

  private isInsideBin(pos: [number, number, number], center: [number, number, number]): boolean {
    return (
      Math.abs(pos[0] - center[0]) <= 0.142 &&
      Math.abs(pos[1] - center[1]) <= 0.142 &&
      pos[2] >= center[2] + 0.01 &&
      pos[2] <= center[2] + 0.12
    );
  }

  getObservation(engine: MujocoEngine): AgentObservation {
    const { q, qd, qfrcBias } = engine.getArmState();
    const { handQ, handQd, handQfrcBias } = engine.getHandState();
    const eePos = engine.getEndEffectorPos();
    const eeMat = engine.getEndEffectorMat();
    const { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
    const bluePos = this.getBallPos(engine, this.blueQposAdr);
    const blueVel = this.getBlueVel(engine);
    const r1 = this.getBallPos(engine, this.red1QposAdr);
    const r2 = this.getBallPos(engine, this.red2QposAdr);
    const d1 = Math.hypot(r1[0] - eePos[0], r1[1] - eePos[1], r1[2] - eePos[2]);
    const d2 = Math.hypot(r2[0] - eePos[0], r2[1] - eePos[1], r2[2] - eePos[2]);
    const nearRed = d1 <= d2 ? r1 : r2;
    const hc = engine.metrics.handContact;

    const dropTarget: [number, number, number] = [
      this.binTargetCenter[0],
      this.binTargetCenter[1],
      this.binTargetCenter[2] + 0.12
    ];

    return {
      scenario: 'bin_sorting',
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
      objectPos: bluePos,
      objectVel: blueVel,
      targetPos: dropTarget,
      sloshAngles: [0, 0],
      sloshAngVels: [0, 0],
      impactForceN: hc.totalHandForceN,
      phase: Math.min(1, engine.metrics.simTime / this.maxDurationS),
      extra: {
        redX: nearRed[0],
        redY: nearRed[1],
        redZ: nearRed[2],
        binSourceX: this.binSourceCenter[0],
        binSourceY: this.binSourceCenter[1],
        binTargetX: this.binTargetCenter[0],
        binTargetY: this.binTargetCenter[1],
        binFloorZ: this.binTargetCenter[2],
        handContactN: hc.totalHandForceN,
        fingerPartsTouching: hc.activePartsCount,
        blueContacted: this.blueContacted ? 1 : 0,
        blueLifted: this.blueLiftedClear ? 1 : 0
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

  afterStep(engine: MujocoEngine, action: AgentAction): void {
    const bluePos = this.getBallPos(engine, this.blueQposAdr);
    const eePos = engine.getEndEffectorPos();
    const hc = engine.metrics.handContact;

    if (engine.metrics.stepCount % 5 === 0 && this.actualArc.length < 280) {
      this.actualArc.push([bluePos[0], bluePos[1], bluePos[2]]);
    }

    const dBlue = Math.hypot(bluePos[0] - eePos[0], bluePos[1] - eePos[1], bluePos[2] - (eePos[2] - 0.042));
    if (dBlue < this.minDistToBlueM) this.minDistToBlueM = dBlue;

    const closureNow = action.handGraspClosure ?? 0;
    if (!this.blueContacted && dBlue > 0.055) {
      this.preGrabClosureSum += closureNow;
      this.preGrabClosureCount += 1;
    } else if (this.blueContacted && !this.isInsideBin(bluePos, this.binTargetCenter)) {
      this.postGrabClosureSum += closureNow;
      this.postGrabClosureCount += 1;
    }

    if (hc.totalHandForceN > 0.2 && hc.activePartsCount >= 2) {
      if (!this.blueContacted) {
        this.blueContacted = true;
        this.impactRingPos = [...bluePos];
        this.impactRingIntensity = 0.7;
      }
      this.touchedPartsMask |= hc.activePartsMask;
      if (hc.totalHandForceN > this.peakHandForceN) this.peakHandForceN = hc.totalHandForceN;
    }

    if (bluePos[2] > this.maxBlueZ) this.maxBlueZ = bluePos[2];
    if (this.blueContacted && bluePos[2] >= this.binSourceCenter[2] + 0.13) {
      this.blueLiftedClear = true;
    }

    const dBinB = Math.hypot(
      bluePos[0] - this.binTargetCenter[0],
      bluePos[1] - this.binTargetCenter[1]
    );
    if (dBinB < this.minBlueToTargetBinM) this.minBlueToTargetBinM = dBinB;

    if (this.isInsideBin(bluePos, this.binTargetCenter) && hc.activePartsCount === 0) {
      this.bluePlacedSteps += 1;
    }

    if (this.impactRingIntensity > 0) {
      this.impactRingIntensity = Math.max(0, this.impactRingIntensity - engine.dt * 1.4);
    }
  }

  isDone(engine: MujocoEngine): boolean {
    return engine.metrics.simTime >= this.maxDurationS;
  }

  private countUniqueParts(): number {
    let c = 0;
    for (let b = 0; b < 6; b++) if ((this.touchedPartsMask & (1 << b)) !== 0) c++;
    return c;
  }

  evaluateTrial(engine: MujocoEngine): ScenarioEvaluation {
    const bluePos = this.getBallPos(engine, this.blueQposAdr);
    const r1 = this.getBallPos(engine, this.red1QposAdr);
    const r2 = this.getBallPos(engine, this.red2QposAdr);

    const blueInTargetBin = this.isInsideBin(bluePos, this.binTargetCenter);
    const red1StillInSource = this.isInsideBin(r1, this.binSourceCenter);
    const red2StillInSource = this.isInsideBin(r2, this.binSourceCenter);
    const redDistractorDisturbed = !red1StillInSource || !red2StillInSource;
    void this.initRed1Pos;
    void this.initRed2Pos;

    const parts = this.countUniqueParts();
    const blueBallPicked = this.blueContacted && parts >= 3;
    const blueBallPlacedInTargetBin = blueBallPicked && this.blueLiftedClear && blueInTargetBin && red1StillInSource && red2StillInSource;

    const endDistToBinBCm = Number(
      (Math.hypot(bluePos[0] - this.binTargetCenter[0], bluePos[1] - this.binTargetCenter[1]) * 100).toFixed(2)
    );
    const maxBlueLiftCm = Number(((this.maxBlueZ - (this.binSourceCenter[2] + 0.044)) * 100).toFixed(2));

    this.lastDiscrepancy = {
      scenario: 'bin_sorting',
      trialIndex: this.trialIndex,
      taskErrorCm: endDistToBinBCm,
      peakImpactForceN: Number(this.peakHandForceN.toFixed(2)),
      fingerPartsContacted: parts,
      minPocketDistCm: Number((this.minDistToBlueM * 100).toFixed(2)),
      blueBallPicked,
      blueBallLifted: this.blueLiftedClear,
      blueBallPlacedInTargetBin,
      redDistractorDisturbed,
      maxBlueLiftCm,
      blueToTargetBinCm: endDistToBinBCm,
      closureAtArrival: Number((this.preGrabClosureCount > 0 ? this.preGrabClosureSum / this.preGrabClosureCount : 0).toFixed(3)),
      postContactClosure: Number((this.postGrabClosureCount > 0 ? this.postGrabClosureSum / this.postGrabClosureCount : 0).toFixed(3)),
      ballDropped: bluePos[2] < 0.12
    };

    return {
      taskErrorCm: endDistToBinBCm,
      peakImpactN: Number(this.peakHandForceN.toFixed(2)),
      maxSloshDeg: 0,
      spillCount: 0,
      success: blueBallPlacedInTargetBin,
      discrepancy: this.lastDiscrepancy
    };
  }

  getPhysicalHints(): PhysicalDiscrepancy {
    return this.lastDiscrepancy;
  }

  getTrueHiddenParams(): LatentPhysicsEstimate {
    return {
      spinAccelY: 0,
      payloadMassKg: 0.11,
      sloshFreqHz: 0,
      frictionMu: 0,
      softCatchDamping: 0.5
    };
  }

  getTrialConfigSummary(): string {
    const fmt = (p: [number, number, number]) => {
      const dx = (p[0] - this.binSourceCenter[0]) * 100;
      const dy = (p[1] - this.binSourceCenter[1]) * 100;
      return `(${dx >= 0 ? '+' : ''}${dx.toFixed(1)}, ${dy >= 0 ? '+' : ''}${dy.toFixed(1)})cm`;
    };
    return `Bin A Random Layout · Blue${fmt(this.initBluePos)} · Red1${fmt(this.initRed1Pos)} · Red2${fmt(this.initRed2Pos)}`;
  }

  getRenderOverlay(): RenderTelemetryOverlay {
    return {
      predictedArc: [],
      actualArc: this.actualArc,
      targetPos: [this.binTargetCenter[0], this.binTargetCenter[1], this.binTargetCenter[2] + 0.08],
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
