export type ScenarioId = 'baseball' | 'bin_sorting' | 'slosh_cup' | 'curling';

export type BinDeclutterMode = 'single_shot' | 'singulation_1skill' | 'binC_2skill';

export type AgentKind =
  | 'digital_dna'
  | 'heavy_mlp256'
  | 'heavy_lstm128'
  | 'act_tf_0ms'
  | 'act_tf_cpu'
  | 'diffusion_0ms'
  | 'diffusion_cpu'
  | 'classical_fsm'
  | 'standard_mlp'
  | 'compact_gru'
  | 'baseline_mlp'
  | 'diffusion_act'
  | 'vla_delay';

export interface DigitalDnaGenome {
  schemaVersion: '1.0.0';
  genomeId: string;
  scenarioHint: 'baseball' | 'bin_sorting' | 'slosh_cup' | 'curling' | 'universal';
  description?: string;
  createdAt: string;
  evolutionMeta?: {
    generations?: number;
    seed?: number;
    bestFitness?: number;
    author?: string;
  };
  topology: {
    inputDim: number;
    neuronCount: number;
    memDim: number;
    outputDim: number;
  };
  weights: {
    W_phys: number[];
    W_mem: number[];
    b_soma: number[];
    tau_m: number[];
    g_mod: number[];
    W_elig: number[];
    alpha_mem: number[];
    beta_mem: number[];
    W_out: number[];
    b_out: number[];
  };
  priors: {
    spinAccelY: number;
    payloadMassKg: number;
    sloshFreqHz: number;
    frictionMu: number;
    softCatchDamping: number;
  };
  plasticity: {
    lrSpin: number;
    lrMass: number;
    lrSlosh: number;
    lrFriction: number;
    lrDamping: number;
    neuromodGain: number;
  };
  controlGains: {
    kpTask: number;
    kdTask: number;
    kpJoint: number;
    kdJoint: number;
    inputShapingGain: number;
    energyWeight: number;
  };
}

export interface LatentPhysicsEstimate {
  spinAccelY: number;
  payloadMassKg: number;
  sloshFreqHz: number;
  frictionMu: number;
  softCatchDamping: number;
}

export interface DisturbanceParams {
  // Baseball
  spinAccelY: number;
  windDrag: number;
  ballRestitution: number;
  // Slosh Cup
  payloadMultiplier: number;
  sloshDamping: number;
  // Curling
  frictionMu: number;
  targetDistance: number;
}

export interface NeuromodulationSignal {
  sourceText: string;
  language: 'ko' | 'en' | 'mixed';
  spinBiasDelta: number;
  dampingDelta: number;
  massMultiplierBias: number;
  speedScaleDelta: number;
  frictionOverride: number | null;
  frictionDelta: number;
  matchedRules: string[];
  summaryBadges: string[];
}

export interface AgentObservation {
  scenario: ScenarioId;
  simTime: number;
  dt: number;
  // 6 Arm DoFs
  q: Float64Array;
  qd: Float64Array;
  qfrcBias: Float64Array;
  // 12 Dexterous Hand DoFs (4 fingers x 3 joints = 12 actuators)
  handQ: Float64Array;
  handQd: Float64Array;
  handQfrcBias: Float64Array;
  eePos: [number, number, number];
  eeVel: [number, number, number];
  eeMat: Float64Array;
  jacP: Float64Array;
  jacR: Float64Array;
  // Scenario-specific task observations
  objectPos: [number, number, number];
  objectVel: [number, number, number];
  targetPos: [number, number, number];
  sloshAngles: [number, number];
  sloshAngVels: [number, number];
  impactForceN: number;
  phase: number;
  extra: Record<string, number>;
}

export interface AgentAction {
  torques: Float64Array;      // 6 arm joint torques (Nm)
  handTorques: Float64Array;  // 12 dexterous hand joint torques (Nm)
  predictedTargetPos?: [number, number, number];
  desiredEePos?: [number, number, number];
  commandedImpulseVel?: number;
  handGraspClosure?: number;  // 0 (open) .. 1 (closed grasp)
}

export interface PhysicalDiscrepancy {
  scenario: ScenarioId;
  trialIndex: number;
  taskErrorCm: number;
  observedSpinAccelY?: number;
  peakImpactForceN?: number;
  lateralErrorM?: number;
  // Genuine 4-finger physical baseball grab & active control telemetry
  caughtAndHeld?: boolean;
  holdDurationS?: number;
  fingerPartsContacted?: number;
  minPocketDistCm?: number;
  closureAtArrival?: number;
  postContactClosure?: number;
  insidePocketRatio?: number;
  openedBeforeCatch?: boolean;
  opposingGripAchieved?: boolean;
  controlRollHeld?: boolean;
  endLocalOffsetCm?: [number, number, number];
  // Genuine 5-finger Color-Selective Bin Pick-and-Place telemetry
  ballDropped?: boolean;
  blueBallPicked?: boolean;
  blueBallLifted?: boolean;
  blueBallPlacedInTargetBin?: boolean;
  redDistractorDisturbed?: boolean;
  redBallsTotal?: number;
  redClearedToBinC?: number;
  noRedInBinB?: boolean;
  strictZeroSpill?: boolean;
  declutterMode?: BinDeclutterMode;
  maxBlueLiftCm?: number;
  blueToTargetBinCm?: number;
  observedPayloadMassKg?: number;
  observedSloshFreqHz?: number;
  maxSloshDeg?: number;
  spillCount?: number;
  measuredLaunchVel?: number;
  measuredSlideDist?: number;
  deducedFrictionMu?: number;
  overshootM?: number;
}

export interface TrialMetrics {
  trialIndex: number;
  scenario: ScenarioId;
  agentKind: AgentKind;
  agentName: string;
  seed: number;
  taskErrorCm: number;
  mechanicalEnergyJ: number;
  armEnergyJ: number;
  handEnergyJ: number;
  jerkIntegral: number;
  peakImpactN: number;
  maxSloshDeg: number;
  spillCount: number;
  success: boolean;
  inferenceLatencyMs: number;
  flopsPerStep: number;
  estimatedPhysics: LatentPhysicsEstimate;
  truePhysics: LatentPhysicsEstimate;
  discrepancy: PhysicalDiscrepancy;
  timestamp: string;
}

export interface FootprintStats {
  name: string;
  shortName: string;
  kind: AgentKind;
  totalDofs: number;
  armDofs: number;
  handDofs: number;
  paramCount: number;
  sizeKB: number;
  flopsPerStep: number;       // Exact FLOPs (2 * MACs + activations) per control step
  flopsPerSec500Hz: number;   // FLOPs/s at 500 Hz real-time control
  avgInferenceMs: number;
  lastInferenceMs: number;
  oneShotCapable: boolean;
  latencyInjectionMs: number;
}

export interface ModelComparisonRow {
  kind: AgentKind;
  name: string;
  shortName: string;
  paramCount: number;
  sizeKB: number;
  flopsPerStep: number;
  flopsPerSec500Hz: number;
  latencyMs: number;
  oneShotCapable: boolean;
  // Relative savings of Digital DNA compared to this baseline
  paramReductionPct: number;
  sizeReductionPct: number;
  flopsReductionPct: number;
  paramCompressionX: number;
  flopsSpeedupX: number;
  // Optional live benchmark results from current scenario
  trial1ErrorCm?: number;
  trial2ErrorCm?: number;
  trial2EnergyJ?: number;
  trial2HandEnergyJ?: number;
}

export interface RenderTelemetryOverlay {
  predictedArc: [number, number, number][];
  actualArc: [number, number, number][];
  targetPos: [number, number, number];
  desiredEePos: [number, number, number];
  impactRingPos: [number, number, number] | null;
  impactRingIntensity: number;
  sloshAngles: [number, number];
  sloshSpilling: boolean;
  curlingTargetX: number;
  curlingStartX: number;
}
