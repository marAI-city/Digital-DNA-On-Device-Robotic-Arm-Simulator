import type {
  AgentAction,
  AgentKind,
  AgentObservation,
  DigitalDnaGenome,
  FootprintStats,
  LatentPhysicsEstimate,
  NeuromodulationSignal,
  PhysicalDiscrepancy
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

  act(obs: AgentObservation, dt: number): AgentAction;
  onTrialEnd(discrepancy: PhysicalDiscrepancy): void;
  onUserFeedback(signal: NeuromodulationSignal): void;

  getFootprintStats(): FootprintStats;
  getInternalState(): AgentInternalState;
}
