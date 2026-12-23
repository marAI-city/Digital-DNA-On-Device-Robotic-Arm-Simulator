import type {
  AgentAction,
  AgentObservation,
  DisturbanceParams,
  LatentPhysicsEstimate,
  PhysicalDiscrepancy,
  RenderTelemetryOverlay,
  ScenarioId
} from '../types';
import type { MujocoEngine } from '../physics/mujocoEngine';

export interface ScenarioEvaluation {
  taskErrorCm: number;
  peakImpactN: number;
  maxSloshDeg: number;
  spillCount: number;
  success: boolean;
  discrepancy: PhysicalDiscrepancy;
}

export interface BaseScenario {
  readonly id: ScenarioId;
  readonly name: string;
  readonly maxDurationS: number;

  reset(engine: MujocoEngine, seed: number, disturbance: DisturbanceParams, trialIndex: number): void;
  getObservation(engine: MujocoEngine): AgentObservation;
  beforeStep(engine: MujocoEngine, action: AgentAction): void;
  afterStep(engine: MujocoEngine, action: AgentAction): void;
  isDone(engine: MujocoEngine): boolean;
  evaluateTrial(engine: MujocoEngine): ScenarioEvaluation;
  getPhysicalHints(): PhysicalDiscrepancy;
  getTrueHiddenParams(): LatentPhysicsEstimate;
  getRenderOverlay(predictedTarget?: [number, number, number]): RenderTelemetryOverlay;
  getTrialConfigSummary?(): string;
}

export const DEFAULT_DISTURBANCE: DisturbanceParams = {
  spinAccelY: 1.0,
  windDrag: 0.04,
  ballRestitution: 0.85,
  payloadMultiplier: 2.8,
  sloshDamping: 0.06,
  frictionMu: 0.09,
  targetDistance: 1.15
};
