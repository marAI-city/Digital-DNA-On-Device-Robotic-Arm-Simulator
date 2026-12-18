export type ScenarioId = 'baseball' | 'slosh_cup' | 'curling';

export type AgentKind = 'digital_dna' | 'baseline_mlp' | 'vla_delay';

export interface DigitalDnaGenome {
  schemaVersion: '1.0.0';
  genomeId: string;
  scenarioHint: 'baseball' | 'slosh_cup' | 'curling' | 'universal';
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
  spinAccelY: number;       // m/s^2 lateral Magnus acceleration (-4.5..4.5)
  windDrag: number;         // crosswind drag coeff (0..0.35)
  ballRestitution: number;  // 0.3..0.95
  // Slosh Cup
  payloadMultiplier: number; // 1.0..4.0x
  sloshDamping: number;      // 0.02..0.25
  // Curling
  frictionMu: number;        // 0.05..0.60
  targetDistance: number;    // 0.8..1.5 m
}

export interface NeuromodulationSignal {
  sourceText: string;
  language: 'ko' | 'en' | 'mixed';
  spinBiasDelta: number;      // m/s^2 delta
  dampingDelta: number;       // soft-catch / compliance delta
  massMultiplierBias: number; // additive mass bias (kg)
  speedScaleDelta: number;    // slow down / speed up (-0.4..0.4)
  frictionOverride: number | null; // direct friction estimate hint if mentioned
  frictionDelta: number;      // relative friction adjustment
  matchedRules: string[];
  summaryBadges: string[];
}

export interface AgentObservation {
  scenario: ScenarioId;
  simTime: number;
  dt: number;
  q: Float64Array;          // 6 arm joint angles
  qd: Float64Array;         // 6 arm joint velocities
  qfrcBias: Float64Array;   // 6 gravity+Coriolis bias torques
  eePos: [number, number, number];
  eeVel: [number, number, number];
  eeMat: Float64Array;      // 3x3 rotation matrix
  jacP: Float64Array;       // 3 x 6 translational Jacobian (arm DoFs)
  jacR: Float64Array;       // 3 x 6 rotational Jacobian (arm DoFs)
  // Scenario-specific task observations
  objectPos: [number, number, number];
  objectVel: [number, number, number];
  targetPos: [number, number, number];
  sloshAngles: [number, number];
  sloshAngVels: [number, number];
  impactForceN: number;
  // Nominal trajectory / hint signals provided by scenario kinematics
  phase: number;
  extra: Record<string, number>;
}

export interface AgentAction {
  torques: Float64Array; // 6 joint torques (Nm)
  predictedTargetPos?: [number, number, number];
  desiredEePos?: [number, number, number];
  commandedImpulseVel?: number;
}

export interface PhysicalDiscrepancy {
  scenario: ScenarioId;
  trialIndex: number;
  taskErrorCm: number;
  // Scenario 1: Baseball
  observedSpinAccelY?: number;
  peakImpactForceN?: number;
  lateralErrorM?: number;
  // Scenario 2: Slosh Cup
  observedPayloadMassKg?: number;
  observedSloshFreqHz?: number;
  maxSloshDeg?: number;
  spillCount?: number;
  // Scenario 3: Curling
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
  jerkIntegral: number;
  peakImpactN: number;
  maxSloshDeg: number;
  spillCount: number;
  success: boolean;
  inferenceLatencyMs: number;
  estimatedPhysics: LatentPhysicsEstimate;
  truePhysics: LatentPhysicsEstimate;
  discrepancy: PhysicalDiscrepancy;
  timestamp: string;
}

export interface FootprintStats {
  name: string;
  kind: AgentKind;
  paramCount: number;
  sizeKB: number;
  avgInferenceMs: number;
  lastInferenceMs: number;
  oneShotCapable: boolean;
  latencyInjectionMs: number;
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
