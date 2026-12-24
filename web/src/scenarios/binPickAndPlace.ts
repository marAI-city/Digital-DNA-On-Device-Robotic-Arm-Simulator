import type {
  AgentAction,
  AgentObservation,
  BinDeclutterMode,
  DisturbanceParams,
  LatentPhysicsEstimate,
  PhysicalDiscrepancy,
  RenderTelemetryOverlay
} from '../types';
import { buildScenarioMjcf } from '../physics/mjcfBuilder';
import type { MujocoEngine } from '../physics/mujocoEngine';
import { SeededRNG } from '../utils/prng';
import type { BaseScenario, ScenarioEvaluation } from './baseScenario';

type CoordPhase = 'clear_red' | 'pick_blue' | 'hover_return' | 'done';

/**
 * Scenario 2 (Multi-Task Generalization & Clutter-Scaling Benchmark):
 * 21-DoF Human 5-Finger Color-Selective Bin Pick-and-Place (Red/Blue Ball Sorting).
 *
 * Supports:
 *  - Variable Red distractor count K in {1..10} inside 30x30 cm Source Bin A
 *  - 3 regimes matching the JCDE paper:
 *      1) 'single_shot': Direct Blue -> Bin B extraction (no decluttering)
 *      2) 'singulation_1skill': Closed-loop 1-10 Hz coordinator reusing the pick skill (912 B DNA / 1-Skill heavy)
 *      3) 'binC_2skill': Closed-loop coordinator invoking dedicated clear_red -> Amber Bin C skill (1,824 B DNA / 2-Skill heavy)
 */
export class BinPickAndPlaceScenario implements BaseScenario {
  public readonly id = 'bin_sorting' as const;
  public readonly name = '21-DoF 5-Finger Color-Selective Bin Pick-and-Place (Blue→Bin B)';

  public numRedBalls = 2;
  public declutterMode: BinDeclutterMode = 'single_shot';

  public get maxDurationS(): number {
    return this.declutterMode === 'single_shot' ? 2.20 : 14.50;
  }

  private disturbance!: DisturbanceParams;
  private trialIndex = 1;

  private blueQposAdr = -1;
  private blueDofAdr = -1;
  private redQposAdrs: number[] = [];
  private redDofAdrs: number[] = [];

  private readonly binSourceCenter: [number, number, number] = [0.56, -0.22, 0.24];
  private readonly binTargetCenter: [number, number, number] = [0.56, 0.24, 0.24];
  private readonly binAuxCenter: [number, number, number] = [0.36, -0.52, 0.24];

  private initBluePos: [number, number, number] = [0.56, -0.22, 0.284];
  private initRedPositions: [number, number, number][] = [];
  private actualArc: [number, number, number][] = [];
  private lastDesiredEe: [number, number, number] = [0.56, -0.22, 0.46];

  // Real-time interactive Bin-C decluttering state machine
  private coordPhase: CoordPhase = 'pick_blue';
  private nextPhaseAfterHover: 'clear_red' | 'pick_blue' = 'pick_blue';
  private coordPass = 0;
  private readonly maxCoordPasses = 4;
  private phaseSteps = 0;
  private activeRedIdx = -1;
  private attemptedRedIndices = new Set<number>();
  private needsPolicyReset = false;
  private redClearedCount = 0;
  private clearSettledSteps = 0;

  // Hover-return PD torque buffers
  private hoverArmTau = new Float64Array(6);
  private hoverHandTau = new Float64Array(15);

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

  setConfig(cfg: { numRedBalls?: number; declutterMode?: BinDeclutterMode }): void {
    if (typeof cfg.numRedBalls === 'number') {
      this.numRedBalls = Math.max(1, Math.min(10, Math.round(cfg.numRedBalls)));
    }
    if (cfg.declutterMode) {
      this.declutterMode = cfg.declutterMode;
    }
  }

  getCoordStatusLabel(): string {
    if (this.declutterMode === 'single_shot') return `Single-Shot (K=${this.numRedBalls})`;
    const modeTag = this.declutterMode === 'binC_2skill' ? '2-Skill Bin-C' : '1-Skill Singul.';
    const ph =
      this.coordPhase === 'clear_red'
        ? `Clear Red #${this.activeRedIdx + 1}→Bin C`
        : this.coordPhase === 'hover_return'
          ? 'Hover Return'
          : this.coordPhase === 'pick_blue'
            ? `Pick Blue→Bin B (P${this.coordPass + 1})`
            : 'Complete';
    return `${modeTag} · K=${this.numRedBalls} · ${ph} · Cleared=${this.redClearedCount}`;
  }

  reset(engine: MujocoEngine, seed: number, disturbance: DisturbanceParams, trialIndex: number): void {
    this.disturbance = { ...disturbance };
    this.trialIndex = trialIndex;

    const K = this.numRedBalls;
    const includeAuxBinC = this.declutterMode !== 'single_shot';
    const xml = buildScenarioMjcf({
      scenario: 'bin_sorting',
      disturbance: this.disturbance,
      numRedBalls: K,
      includeAuxBinC
    });
    engine.loadXml(xml, `bin_sorting_k${K}_c${includeAuxBinC ? 1 : 0}.xml`);

    // Ready hovering posture above Bin A with 5-finger palm facing DOWNWARD (-Z) and wide open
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
    this.redQposAdrs = Array.from({ length: K }, (_, i) => engine.getJointQposAdr(`red_ball_${i + 1}_free`));
    this.redDofAdrs = Array.from({ length: K }, (_, i) => engine.getJointDofAdr(`red_ball_${i + 1}_free`));

    const ballZ = this.binSourceCenter[2] + 0.044;
    const rng = new SeededRNG(seed * 613 + trialIndex * 997 + 41);
    const blueX = this.binSourceCenter[0] + rng.range(-0.072, 0.072);
    const blueY = this.binSourceCenter[1] + rng.range(-0.072, 0.072);

    const pts: [number, number][] = [[blueX, blueY]];
    if (K === 2 && !includeAuxBinC) {
      // Exact legacy 2-ball placement sequence (preserves Vitest Test 7 determinism!)
      const placeDistractor = (existing: [number, number][]): [number, number] => {
        for (let attempt = 0; attempt < 60; attempt++) {
          const rx = this.binSourceCenter[0] + rng.range(-0.102, 0.102);
          const ry = this.binSourceCenter[1] + rng.range(-0.102, 0.102);
          if (existing.every(([ex, ey]) => Math.hypot(rx - ex, ry - ey) >= 0.115)) return [rx, ry];
        }
        const fx = blueX > this.binSourceCenter[0] ? this.binSourceCenter[0] - 0.10 : this.binSourceCenter[0] + 0.10;
        const fy = blueY > this.binSourceCenter[1] ? this.binSourceCenter[1] - 0.10 : this.binSourceCenter[1] + 0.10;
        return [fx, fy];
      };
      const r1 = placeDistractor(pts);
      pts.push(r1);
      const r2 = placeDistractor(pts);
      pts.push(r2);
    } else {
      // Dense non-overlapping packing inside 30x30 cm Bin A (matches paper K=2..10 scaling!)
      const minSep = K <= 2 ? 0.115 : K <= 4 ? 0.088 : K <= 6 ? 0.080 : K <= 8 ? 0.077 : 0.0755;
      for (let i = 0; i < K; i++) {
        let placed: [number, number] | null = null;
        for (let att = 0; att < 300; att++) {
          const rx = this.binSourceCenter[0] + rng.range(-0.104, 0.104);
          const ry = this.binSourceCenter[1] + rng.range(-0.104, 0.104);
          if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= minSep)) {
            placed = [rx, ry];
            break;
          }
        }
        if (!placed) {
          outer: for (let gx = -0.102; gx <= 0.102; gx += 0.024) {
            for (let gy = -0.102; gy <= 0.102; gy += 0.024) {
              const rx = this.binSourceCenter[0] + gx;
              const ry = this.binSourceCenter[1] + gy;
              if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= 0.0745)) {
                placed = [rx, ry];
                break outer;
              }
            }
          }
        }
        pts.push(placed ?? [this.binSourceCenter[0] + rng.range(-0.10, 0.10), this.binSourceCenter[1] + rng.range(-0.10, 0.10)]);
      }
    }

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

    setBall(this.blueQposAdr, pts[0][0], pts[0][1], ballZ);
    this.initBluePos = [pts[0][0], pts[0][1], ballZ];
    this.initRedPositions = [];
    for (let i = 0; i < K; i++) {
      setBall(this.redQposAdrs[i], pts[i + 1][0], pts[i + 1][1], ballZ);
      this.initRedPositions.push([pts[i + 1][0], pts[i + 1][1], ballZ]);
    }

    engine.forward();
    engine.resetMetrics();

    this.actualArc = [[this.initBluePos[0], this.initBluePos[1], ballZ]];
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

    // Initialize decluttering coordinator state
    this.coordPass = 0;
    this.phaseSteps = 0;
    this.activeRedIdx = -1;
    this.attemptedRedIndices.clear();
    this.redClearedCount = 0;
    this.clearSettledSteps = 0;
    this.needsPolicyReset = false;

    if (this.declutterMode === 'single_shot') {
      this.coordPhase = 'pick_blue';
      engine.includeRedTactile = false;
      engine.targetTactileGeomId = -1;
    } else {
      // Check if >= 2 Red balls tightly surround Blue (< 9.5 cm) -> clear closest first!
      const tight = this.initRedPositions.filter(
        (rp) => Math.hypot(rp[0] - this.initBluePos[0], rp[1] - this.initBluePos[1]) < 0.095
      ).length;
      if (tight >= 2 && this.selectNextObstructingRed(engine)) {
        this.enterClearRedPhase(engine);
      } else {
        this.enterPickBluePhase(engine);
      }
    }
  }

  private getBallPos(engine: MujocoEngine, qAdr: number): [number, number, number] {
    if (!engine.data || qAdr < 0) return [0, 0, 0];
    return [engine.data.qpos[qAdr], engine.data.qpos[qAdr + 1], engine.data.qpos[qAdr + 2]];
  }

  private getBallVel(engine: MujocoEngine, dofAdr: number): [number, number, number] {
    if (!engine.data || dofAdr < 0) return [0, 0, 0];
    return [engine.data.qvel[dofAdr], engine.data.qvel[dofAdr + 1], engine.data.qvel[dofAdr + 2]];
  }

  private isInsideBin(pos: [number, number, number], center: [number, number, number], half = 0.142): boolean {
    return (
      Math.abs(pos[0] - center[0]) <= half &&
      Math.abs(pos[1] - center[1]) <= half &&
      pos[2] >= center[2] + 0.01 &&
      pos[2] <= center[2] + 0.14
    );
  }

  private selectNextObstructingRed(engine: MujocoEngine): boolean {
    const bluePos = this.getBallPos(engine, this.blueQposAdr);
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let i = 0; i < this.redQposAdrs.length; i++) {
      if (this.attemptedRedIndices.has(i)) continue;
      const rp = this.getBallPos(engine, this.redQposAdrs[i]);
      if (!this.isInsideBin(rp, this.binSourceCenter, 0.145)) continue;
      const dist = Math.hypot(rp[0] - bluePos[0], rp[1] - bluePos[1]);
      if (dist < 0.130 && dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) return false;
    this.activeRedIdx = bestIdx;
    this.attemptedRedIndices.add(bestIdx);
    return true;
  }

  private enterClearRedPhase(engine: MujocoEngine): void {
    this.coordPhase = 'clear_red';
    this.phaseSteps = 0;
    this.clearSettledSteps = 0;
    this.needsPolicyReset = true;
    engine.includeRedTactile = true;
    engine.targetTactileGeomId = engine.getGeomId(`red_ball_${this.activeRedIdx + 1}_geom`);
  }

  private enterPickBluePhase(engine: MujocoEngine): void {
    this.coordPhase = 'pick_blue';
    this.phaseSteps = 0;
    this.bluePlacedSteps = 0;
    this.needsPolicyReset = true;
    engine.includeRedTactile = false;
    engine.targetTactileGeomId = engine.getGeomId('blue_ball_geom');
  }

  private enterHoverReturn(engine: MujocoEngine, next: 'clear_red' | 'pick_blue'): void {
    this.coordPhase = 'hover_return';
    this.nextPhaseAfterHover = next;
    this.phaseSteps = 0;
    engine.includeRedTactile = false;
    engine.targetTactileGeomId = -1;
  }

  getObservation(engine: MujocoEngine): AgentObservation {
    const { q, qd, qfrcBias } = engine.getArmState();
    const { handQ, handQd, handQfrcBias } = engine.getHandState();
    const eePos = engine.getEndEffectorPos();
    const eeMat = engine.getEndEffectorMat();
    const { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
    const hc = engine.metrics.handContact;

    const isClearing = this.declutterMode !== 'single_shot' && this.coordPhase === 'clear_red' && this.activeRedIdx >= 0;
    const objAdr = isClearing ? this.redQposAdrs[this.activeRedIdx] : this.blueQposAdr;
    const objDof = isClearing ? this.redDofAdrs[this.activeRedIdx] : this.blueDofAdr;
    const goalBin = isClearing ? this.binAuxCenter : this.binTargetCenter;

    const objPos = this.getBallPos(engine, objAdr);
    const objVel = this.getBallVel(engine, objDof);

    // Closest other ball relative to end-effector
    let nearOther: [number, number, number] = [0.50, -0.16, 0.284];
    let bestD = Infinity;
    const otherAdrs = isClearing
      ? [this.blueQposAdr, ...this.redQposAdrs.filter((_, idx) => idx !== this.activeRedIdx)]
      : this.redQposAdrs;
    for (const adr of otherAdrs) {
      const p = this.getBallPos(engine, adr);
      const d = Math.hypot(p[0] - eePos[0], p[1] - eePos[1], p[2] - eePos[2]);
      if (d < bestD) {
        bestD = d;
        nearOther = p;
      }
    }

    const dropTarget: [number, number, number] = [goalBin[0], goalBin[1], goalBin[2] + 0.12];
    const resetFlag = this.needsPolicyReset ? 1 : 0;
    this.needsPolicyReset = false;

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
      objectPos: objPos,
      objectVel: objVel,
      targetPos: dropTarget,
      sloshAngles: [0, 0],
      sloshAngVels: [0, 0],
      impactForceN: hc.totalHandForceN,
      phase: Math.min(1, engine.metrics.simTime / this.maxDurationS),
      extra: {
        redX: nearOther[0],
        redY: nearOther[1],
        redZ: nearOther[2],
        binSourceX: this.binSourceCenter[0],
        binSourceY: this.binSourceCenter[1],
        binTargetX: goalBin[0],
        binTargetY: goalBin[1],
        binFloorZ: goalBin[2],
        handContactN: hc.totalHandForceN,
        fingerPartsTouching: hc.activePartsCount,
        blueContacted: this.blueContacted ? 1 : 0,
        blueLifted: this.blueLiftedClear ? 1 : 0,
        subskill: isClearing && this.declutterMode === 'binC_2skill' ? 1 : 0,
        resetPolicy: resetFlag,
        hoverReturn: this.coordPhase === 'hover_return' ? 1 : 0
      }
    };
  }

  beforeStep(engine: MujocoEngine, action: AgentAction): void {
    engine.clearExternalForces();
    if (this.declutterMode !== 'single_shot' && this.coordPhase === 'hover_return') {
      // Smooth joint-space lift & return to open-hand hover above Bin A (matches paper exactly!)
      const { q, qd, qfrcBias } = engine.getArmState();
      const { handQ, handQd, handQfrcBias } = engine.getHandState();
      const qHover = [-0.42, 0.34, 1.38, -0.15, 0.0, 0.0];
      const hHover = [-0.30, -0.44, -0.14, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06, -0.44, -0.14, -0.06];
      const kpArm = [110, 120, 110, 32, 24, 24];
      const kdArm = [22, 24, 22, 5.5, 4.0, 4.0];
      const liftPhase = this.phaseSteps < 110;
      const qTarget = liftPhase ? [q[0], 0.15, 1.25, Math.PI / 2 - 1.40, 0.0, 0.0] : qHover;
      for (let i = 0; i < 6; i++) {
        this.hoverArmTau[i] = qfrcBias[i] + kpArm[i] * (qTarget[i] - q[i]) - kdArm[i] * qd[i];
      }
      for (let i = 0; i < 15; i++) {
        this.hoverHandTau[i] = handQfrcBias[i] + 9.0 * (hHover[i] - handQ[i]) - 0.9 * handQd[i];
      }
      engine.setArmTorques(this.hoverArmTau);
      engine.setHandTorques(this.hoverHandTau);
      return;
    }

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

    if (engine.metrics.stepCount % 5 === 0 && this.actualArc.length < 400) {
      this.actualArc.push([bluePos[0], bluePos[1], bluePos[2]]);
    }

    // Track Blue-target physical metrics only during pick_blue (or single_shot)
    if (this.declutterMode === 'single_shot' || this.coordPhase === 'pick_blue') {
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

      const dBinB = Math.hypot(bluePos[0] - this.binTargetCenter[0], bluePos[1] - this.binTargetCenter[1]);
      if (dBinB < this.minBlueToTargetBinM) this.minBlueToTargetBinM = dBinB;

      if (this.isInsideBin(bluePos, this.binTargetCenter) && hc.activePartsCount === 0) {
        this.bluePlacedSteps += 1;
      }
    }

    if (this.impactRingIntensity > 0) {
      this.impactRingIntensity = Math.max(0, this.impactRingIntensity - engine.dt * 1.4);
    }

    // Advance interactive Bin-C decluttering state machine
    if (this.declutterMode !== 'single_shot' && this.coordPhase !== 'done') {
      this.phaseSteps += 1;

      if (this.coordPhase === 'clear_red') {
        const rp = this.getBallPos(engine, this.redQposAdrs[this.activeRedIdx]);
        if (this.isInsideBin(rp, this.binAuxCenter, 0.135) && hc.activePartsCount === 0) {
          this.clearSettledSteps += 1;
        }
        if (this.phaseSteps >= 1050 || this.clearSettledSteps >= 60) {
          if (this.isInsideBin(rp, this.binAuxCenter, 0.135)) {
            this.redClearedCount += 1;
          }
          this.enterHoverReturn(engine, 'pick_blue');
        }
      } else if (this.coordPhase === 'hover_return') {
        if (this.phaseSteps >= 360) {
          if (this.nextPhaseAfterHover === 'clear_red') {
            if (this.selectNextObstructingRed(engine)) {
              this.enterClearRedPhase(engine);
            } else {
              this.enterPickBluePhase(engine);
            }
          } else {
            this.enterPickBluePhase(engine);
          }
        }
      } else if (this.coordPhase === 'pick_blue') {
        if (this.bluePlacedSteps >= 80 || this.phaseSteps >= 1050) {
          if (this.isInsideBin(bluePos, this.binTargetCenter, 0.142)) {
            this.coordPhase = 'done';
            engine.targetTactileGeomId = -1;
          } else {
            this.coordPass += 1;
            if (this.coordPass < this.maxCoordPasses && this.isInsideBin(bluePos, this.binSourceCenter, 0.148)) {
              this.enterHoverReturn(engine, 'clear_red');
            } else {
              this.coordPhase = 'done';
              engine.targetTactileGeomId = -1;
            }
          }
        }
      }
    }
  }

  isDone(engine: MujocoEngine): boolean {
    if (this.declutterMode !== 'single_shot' && this.coordPhase === 'done') return true;
    return engine.metrics.simTime >= this.maxDurationS;
  }

  private countUniqueParts(): number {
    let c = 0;
    for (let b = 0; b < 6; b++) if ((this.touchedPartsMask & (1 << b)) !== 0) c++;
    return c;
  }

  evaluateTrial(engine: MujocoEngine): ScenarioEvaluation {
    engine.includeRedTactile = false;
    engine.targetTactileGeomId = -1;

    const bluePos = this.getBallPos(engine, this.blueQposAdr);
    const blueInTargetBin = this.isInsideBin(bluePos, this.binTargetCenter, 0.142);

    const redPositions = this.redQposAdrs.map((adr) => this.getBallPos(engine, adr));
    const allRedInSource = redPositions.every((p) => this.isInsideBin(p, this.binSourceCenter, 0.145));
    const allRedContained = redPositions.every(
      (p) => this.isInsideBin(p, this.binSourceCenter, 0.145) || this.isInsideBin(p, this.binAuxCenter, 0.135)
    );
    const noRedInBinB = !redPositions.some((p) => this.isInsideBin(p, this.binTargetCenter, 0.148));
    const finalRedInBinC = redPositions.filter((p) => this.isInsideBin(p, this.binAuxCenter, 0.135)).length;
    const redClearedToBinC = Math.max(this.redClearedCount, finalRedInBinC);

    const parts = this.countUniqueParts();
    const blueBallPicked = this.blueContacted && parts >= 3;
    const bluePickedClean = blueBallPicked && this.blueLiftedClear && blueInTargetBin;

    const success =
      this.declutterMode === 'single_shot'
        ? bluePickedClean && allRedInSource
        : bluePickedClean && noRedInBinB;

    const strictZeroSpill = bluePickedClean && (this.declutterMode === 'single_shot' ? allRedInSource : allRedContained);
    const redDistractorDisturbed = this.declutterMode === 'single_shot' ? !allRedInSource : !noRedInBinB;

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
      blueBallPlacedInTargetBin: success,
      redDistractorDisturbed,
      redBallsTotal: this.numRedBalls,
      redClearedToBinC,
      noRedInBinB,
      strictZeroSpill,
      declutterMode: this.declutterMode,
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
      payloadMassKg: 0.11,
      sloshFreqHz: 0,
      frictionMu: 0,
      softCatchDamping: 0.5
    };
  }

  getTrialConfigSummary(): string {
    const dx = (this.initBluePos[0] - this.binSourceCenter[0]) * 100;
    const dy = (this.initBluePos[1] - this.binSourceCenter[1]) * 100;
    const bPosStr = `Blue(${dx >= 0 ? '+' : ''}${dx.toFixed(1)},${dy >= 0 ? '+' : ''}${dy.toFixed(1)})cm`;
    return `${this.getCoordStatusLabel()} · ${bPosStr}`;
  }

  getRenderOverlay(): RenderTelemetryOverlay {
    const isClearing = this.declutterMode !== 'single_shot' && this.coordPhase === 'clear_red';
    const goal = isClearing ? this.binAuxCenter : this.binTargetCenter;
    return {
      predictedArc: [],
      actualArc: this.actualArc,
      targetPos: [goal[0], goal[1], goal[2] + 0.08],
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
