import type {
  AgentAction,
  AgentKind,
  AgentObservation,
  DigitalDnaGenome,
  FootprintStats,
  LatentPhysicsEstimate,
  NeuromodulationSignal,
  PhysicalDiscrepancy,
  ScenarioId
} from '../types';

export interface AgentInternalState {
  neuronActivity: number[];
  memoryTrace: number[];
  neuromodLevel: number;
  estimatedPhysics: LatentPhysicsEstimate;
  adaptationCount: number;
  userHintsApplied: number;
}

export interface BaseAgent {
  readonly kind: AgentKind;
  readonly name: string;

  loadGenome(genome: DigitalDnaGenome): void;
  exportGenome(): DigitalDnaGenome | null;
  resetMemory(): void;
  resetEpisode(): void;
  resetSubskill?(): void;
  preload?(scenario: ScenarioId): Promise<void>;
  setPerceptionNoise?(noise: { posStdM: number; velStdMs: number }): void;

  act(obs: AgentObservation, dt: number): AgentAction;
  actAsync?(obs: AgentObservation, dt: number): Promise<AgentAction>;
  onTrialEnd(discrepancy: PhysicalDiscrepancy): void;
  onUserFeedback(signal: NeuromodulationSignal): void;

  getFootprintStats(): FootprintStats;
  getInternalState(): AgentInternalState;
}
