import type {
  AgentKind,
  DigitalDnaGenome,
  DisturbanceParams,
  FootprintStats,
  LatentPhysicsEstimate,
  NeuromodulationSignal,
  RenderTelemetryOverlay,
  ScenarioId,
  TrialMetrics
} from '../types';
import { MujocoEngine } from '../physics/mujocoEngine';
import { DEFAULT_DISTURBANCE, type BaseScenario } from '../scenarios/baseScenario';
import { BaseballCatchScenario } from '../scenarios/baseballCatch';
import { BinPickAndPlaceScenario } from '../scenarios/binPickAndPlace';
import { SloshCupTransportScenario } from '../scenarios/sloshCupTransport';
import { RobotCurlingScenario } from '../scenarios/robotCurling';
import type { BaseAgent } from '../models/baseAgent';
import { DigitalDnaAgent, setPerceptionNoiseSeed } from '../models/digitalDnaAgent';
import { BaselineMlpAgent } from '../models/baselineMlpAgent';
import { DiffusionActAgent } from '../models/diffusionActAgent';
import { VlaLatencyAgent } from '../models/vlaLatencyAgent';
import { buildModelComparisonTable } from '../models/benchmarkMetrics';
import { PRESET_GENOMES } from '../presets';
import type { ModelComparisonRow } from '../types';

export interface SimListeners {
  onScenarioRebuilt?: (scenario: ScenarioId) => void;
  onTrialCompleted?: (metrics: TrialMetrics) => void;
  onFrameUpdate?: (overlay: RenderTelemetryOverlay) => void;
}

/**
 * Coordinates MuJoCo WASM stepping, active Scenario, active Agent, trial history, and deterministic seeding.
 * Runs headlessly in Vitest or at 60 FPS rendering / 500 Hz physics in the browser.
 */
export class SimulationController {
  public readonly engine = new MujocoEngine();

  private scenarios: Record<ScenarioId, BaseScenario> = {
    baseball: new BaseballCatchScenario(),
    bin_sorting: new BinPickAndPlaceScenario(),
    slosh_cup: new SloshCupTransportScenario(),
    curling: new RobotCurlingScenario()
  };

  private dnaAgent = new DigitalDnaAgent(PRESET_GENOMES.baseball);
  private mlpAgent = new BaselineMlpAgent(42);
  private diffusionAgent = new DiffusionActAgent();
  private vlaAgent = new VlaLatencyAgent(100);
  private liveBenchmarkCache: Partial<
    Record<AgentKind, { trial1ErrorCm: number; trial2ErrorCm: number; trial2EnergyJ: number; trial2HandEnergyJ: number }>
  > = {};

  public activeScenarioId: ScenarioId = 'baseball';
  public activeAgentKind: AgentKind = 'digital_dna';
  public disturbance: DisturbanceParams = { ...DEFAULT_DISTURBANCE };
  public perceptionNoiseMm = 0;
  public seed = 2026;
  public trialIndex = 0;
  public trialHistory: TrialMetrics[] = [];

  public isRunning = false;
  public isPaused = false;
  private trialActive = false;
  private pendingAutoTrials = 0;
  private listeners: SimListeners = {};
  private customGenomeLoaded = false;

  async init(listeners: SimListeners = {}): Promise<void> {
    this.listeners = listeners;
    await this.engine.init();
    this.selectScenario('baseball');
  }

  getScenario(): BaseScenario {
    return this.scenarios[this.activeScenarioId];
  }

  getAgent(): BaseAgent {
    if (this.activeAgentKind === 'baseline_mlp') return this.mlpAgent;
    if (this.activeAgentKind === 'diffusion_act') return this.diffusionAgent;
    if (this.activeAgentKind === 'vla_delay') return this.vlaAgent;
    return this.dnaAgent;
  }

  getAllFootprints(): FootprintStats[] {
    return [
      this.dnaAgent.getFootprintStats(),
      this.mlpAgent.getFootprintStats(),
      this.diffusionAgent.getFootprintStats(),
      this.vlaAgent.getFootprintStats()
    ];
  }

  getModelComparisonSummary(): ModelComparisonRow[] {
    return buildModelComparisonTable(
      this.dnaAgent.getFootprintStats(),
      this.getAllFootprints(),
      this.liveBenchmarkCache
    );
  }

  /**
   * Runs a complete 2-trial (Trial 1 -> Trial 2) comparative benchmark across all 4 models
   * on the currently active scenario & disturbance, preserving the user's selected agent afterward.
   */
  runFullFourModelBenchmark(): ModelComparisonRow[] {
    const prevKind = this.activeAgentKind;
    const prevHistory = [...this.trialHistory];
    const prevTrialIdx = this.trialIndex;
    const kinds: AgentKind[] = ['digital_dna', 'baseline_mlp', 'diffusion_act', 'vla_delay'];

    for (const k of kinds) {
      this.activeAgentKind = k;
      this.trialIndex = 0;
      this.trialHistory = [];
      this.getAgent().resetMemory();
      const t1 = this.runTrialHeadless();
      const t2 = this.runTrialHeadless();
      this.liveBenchmarkCache[k] = {
        trial1ErrorCm: t1.taskErrorCm,
        trial2ErrorCm: t2.taskErrorCm,
        trial2EnergyJ: t2.mechanicalEnergyJ,
        trial2HandEnergyJ: t2.handEnergyJ
      };
    }

    // Restore user's previously active state
    this.activeAgentKind = prevKind;
    this.trialIndex = prevTrialIdx;
    this.trialHistory = prevHistory;
    this.prepareNextTrial(false);
    return this.getModelComparisonSummary();
  }

  setVlaLatencyMs(ms: number): void {
    this.vlaAgent.setLatencyMs(ms);
  }

  setPerceptionNoiseMm(mm: number): void {
    this.perceptionNoiseMm = Math.max(0, Math.min(20, mm));
    const posStdM = this.perceptionNoiseMm / 1000;
    const velStdMs = posStdM * 10; // e.g., 10 mm pos <-> 10 cm/s vel
    this.dnaAgent.perceptionNoise = { posStdM, velStdMs };
  }

  selectScenario(id: ScenarioId, keepCustomGenome = false): void {
    this.activeScenarioId = id;
    this.trialIndex = 0;
    this.trialHistory = [];
    this.pendingAutoTrials = 0;
    this.trialActive = false;
    this.isRunning = false;

    if (!keepCustomGenome && !this.customGenomeLoaded) {
      this.dnaAgent.loadGenome(PRESET_GENOMES[id]);
      this.diffusionAgent.loadGenome(PRESET_GENOMES[id]);
      this.vlaAgent.loadGenome(PRESET_GENOMES[id]);
    } else {
      this.dnaAgent.resetMemory();
      this.diffusionAgent.resetMemory();
      this.vlaAgent.resetMemory();
    }
    this.liveBenchmarkCache = {};

    this.prepareNextTrial(false);
    this.listeners.onScenarioRebuilt?.(id);
  }

  selectAgent(kind: AgentKind): void {
    this.activeAgentKind = kind;
    this.trialIndex = 0;
    this.trialHistory = [];
    this.pendingAutoTrials = 0;
    this.getAgent().resetMemory();
    this.prepareNextTrial(false);
  }

  loadCustomGenome(genome: DigitalDnaGenome): void {
    this.customGenomeLoaded = true;
    this.activeAgentKind = 'digital_dna';
    this.dnaAgent.loadGenome(genome);
    this.trialIndex = 0;
    this.trialHistory = [];
    this.prepareNextTrial(false);
  }

  resetMemory(): void {
    this.trialIndex = 0;
    this.trialHistory = [];
    this.pendingAutoTrials = 0;
    this.getAgent().resetMemory();
    this.prepareNextTrial(false);
  }

  applyUserFeedback(signal: NeuromodulationSignal): void {
    this.getAgent().onUserFeedback(signal);
  }

  setDisturbance(patch: Partial<DisturbanceParams>): void {
    this.disturbance = { ...this.disturbance, ...patch };
    if (!this.trialActive) {
      this.prepareNextTrial(false);
      this.listeners.onScenarioRebuilt?.(this.activeScenarioId);
    }
  }

  prepareNextTrial(startImmediately = true): void {
    const nextIdx = this.trialIndex + 1;
    const scenario = this.getScenario();
    const agent = this.getAgent();
    setPerceptionNoiseSeed(this.seed * 31 + 7);
    agent.resetEpisode();
    scenario.reset(this.engine, this.seed, this.disturbance, nextIdx);
    this.listeners.onScenarioRebuilt?.(this.activeScenarioId);
    this.trialActive = startImmediately;
    this.isRunning = startImmediately;
    this.isPaused = false;
  }

  runNextTrial(): void {
    this.pendingAutoTrials = 0;
    this.prepareNextTrial(true);
  }

  autoRunTrials(count = 5): void {
    this.pendingAutoTrials = Math.max(0, count - 1);
    this.prepareNextTrial(true);
  }

  togglePause(): boolean {
    this.isPaused = !this.isPaused;
    return this.isPaused;
  }

  /**
   * Advances simulation by `steps` physics ticks (500 Hz -> 8-9 steps per 60 FPS frame).
   */
  tickPhysics(steps = 8): RenderTelemetryOverlay {
    const scenario = this.getScenario();
    const agent = this.getAgent();

    if (this.trialActive && !this.isPaused) {
      for (let s = 0; s < steps; s++) {
        const obs = scenario.getObservation(this.engine);
        const action = agent.act(obs, this.engine.dt);
        scenario.beforeStep(this.engine, action);
        this.engine.step();
        scenario.afterStep(this.engine, action);

        if (scenario.isDone(this.engine)) {
          this.finishCurrentTrial();
          break;
        }
      }
    }

    const overlay = scenario.getRenderOverlay();
    this.listeners.onFrameUpdate?.(overlay);
    return overlay;
  }

  /**
   * Synchronously executes a complete trial (used for Vitest benchmarks and headless sweeps).
   */
  runTrialHeadless(): TrialMetrics {
    this.prepareNextTrial(true);
    const scenario = this.getScenario();
    const agent = this.getAgent();

    const maxSteps = Math.ceil(scenario.maxDurationS / this.engine.dt) + 5;
    for (let s = 0; s < maxSteps; s++) {
      const obs = scenario.getObservation(this.engine);
      const action = agent.act(obs, this.engine.dt);
      scenario.beforeStep(this.engine, action);
      this.engine.step();
      scenario.afterStep(this.engine, action);

      if (scenario.isDone(this.engine)) {
        break;
      }
    }
    return this.finishCurrentTrial();
  }

  private finishCurrentTrial(): TrialMetrics {
    const scenario = this.getScenario();
    const agent = this.getAgent();
    this.trialActive = false;
    this.trialIndex += 1;

    const evalRes = scenario.evaluateTrial(this.engine);
    const footprint = agent.getFootprintStats();

    // Trigger 1-shot physics-grounded local plasticity!
    agent.onTrialEnd(evalRes.discrepancy);

    const internal = agent.getInternalState();
    const metrics: TrialMetrics = {
      trialIndex: this.trialIndex,
      scenario: this.activeScenarioId,
      agentKind: agent.kind,
      agentName: agent.name,
      seed: this.seed,
      taskErrorCm: evalRes.taskErrorCm,
      mechanicalEnergyJ: Number(this.engine.metrics.mechanicalEnergyJ.toFixed(2)),
      armEnergyJ: Number(this.engine.metrics.armEnergyJ.toFixed(2)),
      handEnergyJ: Number(this.engine.metrics.handEnergyJ.toFixed(2)),
      jerkIntegral: Number(this.engine.metrics.jerkIntegral.toFixed(1)),
      peakImpactN: evalRes.peakImpactN,
      maxSloshDeg: evalRes.maxSloshDeg,
      spillCount: evalRes.spillCount,
      success: evalRes.success,
      inferenceLatencyMs: footprint.avgInferenceMs,
      flopsPerStep: footprint.flopsPerStep,
      estimatedPhysics: { ...internal.estimatedPhysics },
      truePhysics: scenario.getTrueHiddenParams(),
      discrepancy: evalRes.discrepancy,
      timestamp: new Date().toISOString()
    };

    // Update live benchmark cache so the end-of-experiment lightweighting comparison stays current
    const existing = this.liveBenchmarkCache[agent.kind];
    if (metrics.trialIndex === 1) {
      this.liveBenchmarkCache[agent.kind] = {
        trial1ErrorCm: metrics.taskErrorCm,
        trial2ErrorCm: existing?.trial2ErrorCm ?? metrics.taskErrorCm,
        trial2EnergyJ: metrics.mechanicalEnergyJ,
        trial2HandEnergyJ: metrics.handEnergyJ
      };
    } else if (metrics.trialIndex >= 2) {
      this.liveBenchmarkCache[agent.kind] = {
        trial1ErrorCm: existing?.trial1ErrorCm ?? metrics.taskErrorCm,
        trial2ErrorCm: metrics.taskErrorCm,
        trial2EnergyJ: metrics.mechanicalEnergyJ,
        trial2HandEnergyJ: metrics.handEnergyJ
      };
    }

    this.trialHistory.push(metrics);
    this.listeners.onTrialCompleted?.(metrics);

    if (this.pendingAutoTrials > 0) {
      this.pendingAutoTrials -= 1;
      this.prepareNextTrial(true);
    } else {
      this.isRunning = false;
    }

    return metrics;
  }

  getFootprint(): FootprintStats {
    return this.getAgent().getFootprintStats();
  }

  getEstimatedPhysics(): LatentPhysicsEstimate {
    return this.getAgent().getInternalState().estimatedPhysics;
  }

  getTruePhysics(): LatentPhysicsEstimate {
    return this.getScenario().getTrueHiddenParams();
  }

  exportExperimentLogJson(): string {
    return JSON.stringify(
      {
        platform: 'Digital DNA On-Device Robotic Arm Simulator (JCDE Research Testbed)',
        exportedAt: new Date().toISOString(),
        scenario: this.activeScenarioId,
        agent: this.getFootprint(),
        seed: this.seed,
        disturbance: this.disturbance,
        trials: this.trialHistory
      },
      null,
      2
    );
  }

  exportTrialsCsv(): string {
    const header = [
      'trialIndex',
      'scenario',
      'agentKind',
      'seed',
      'taskErrorCm',
      'mechanicalEnergyJ',
      'armEnergyJ',
      'handEnergyJ',
      'jerkIntegral',
      'peakImpactN',
      'maxSloshDeg',
      'spillCount',
      'success',
      'inferenceLatencyMs',
      'flopsPerStep',
      'estSpin',
      'trueSpin',
      'estMassKg',
      'trueMassKg',
      'estMu',
      'trueMu'
    ].join(',');

    const rows = this.trialHistory.map((t) =>
      [
        t.trialIndex,
        t.scenario,
        t.agentKind,
        t.seed,
        t.taskErrorCm,
        t.mechanicalEnergyJ,
        t.armEnergyJ,
        t.handEnergyJ,
        t.jerkIntegral,
        t.peakImpactN,
        t.maxSloshDeg,
        t.spillCount,
        t.success,
        t.inferenceLatencyMs,
        t.flopsPerStep,
        t.estimatedPhysics.spinAccelY,
        t.truePhysics.spinAccelY,
        t.estimatedPhysics.payloadMassKg,
        t.truePhysics.payloadMassKg,
        t.estimatedPhysics.frictionMu,
        t.truePhysics.frictionMu
      ].join(',')
    );
    return [header, ...rows].join('\n');
  }
}
