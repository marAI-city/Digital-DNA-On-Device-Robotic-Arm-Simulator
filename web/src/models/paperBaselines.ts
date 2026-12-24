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
import {
  encodeBaseballSpatioPhysicalObs,
  decodeBaseballMotorReadout,
  encodeBinSortingObs,
  decodeBinSortingMotorReadout,
  type PerceptionNoiseConfig
} from './digitalDnaAgent';
import type { AgentInternalState, BaseAgent } from './baseAgent';

const SHARED_GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const weightCache = new Map<string, Float32Array>();

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-clamp(x, -16, 16)));
}

async function fetchFloat32Weights(filename: string): Promise<Float32Array> {
  const cached = weightCache.get(filename);
  if (cached) return cached;

  let arr: Float32Array;
  if (typeof window === 'undefined') {
    const fsMod = 'node:fs';
    const pathMod = 'node:path';
    const fs = (await import(/* @vite-ignore */ fsMod)) as { readFileSync: (p: string) => Uint8Array };
    const path = (await import(/* @vite-ignore */ pathMod)) as { resolve: (...a: string[]) => string };
    const cwd = ((globalThis as unknown as { process?: { cwd?: () => string } }).process?.cwd?.() ?? '.');
    const p = path.resolve(cwd, 'public', 'models', filename);
    const buf = fs.readFileSync(p);
    arr = new Float32Array(buf.buffer, buf.byteOffset, Math.floor(buf.byteLength / 4)).slice();
  } else {
    const url = new URL(`./models/${filename}`, window.location.href).href;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to fetch model weights: ${filename} (${res.status})`);
    const ab = await res.arrayBuffer();
    arr = new Float32Array(ab);
  }
  weightCache.set(filename, arr);
  return arr;
}

function defaultEst(): LatentPhysicsEstimate {
  return {
    spinAccelY: 0,
    payloadMassKg: 0.145,
    sloshFreqHz: 2.0,
    frictionMu: 0.25,
    softCatchDamping: 0.5
  };
}

function neutralFallbackAction(obs: AgentObservation, torqueBuf: Float64Array): AgentAction {
  const out = new Float32Array(
    obs.scenario === 'baseball' ? [0, 0, 0, 0, -0.25, -0.8, 0, 0] : [0, 0, 0.35, -1.0, 0, -0.8, 0, 0]
  );
  if (obs.scenario === 'baseball') {
    return decodeBaseballMotorReadout(obs, out, SHARED_GAINS, 0, torqueBuf);
  }
  return decodeBinSortingMotorReadout(obs, out, SHARED_GAINS, torqueBuf);
}

// ============================================================================
// 1. Classical Analytical Bio-Impedance / FSM Controller (0p, 0 KB, 0.85 KFLOPs)
//    Exact Paper Table 3 & Table 9 Analytical Baseline
// ============================================================================
export class ClassicalFsmAgent implements BaseAgent {
  public readonly kind: AgentKind = 'classical_fsm';
  public readonly name = 'Classical Analytical FSM (0p, 0 KB)';

  private obsBuf = new Float32Array(18);
  private out = new Float32Array(8);
  private torqueBuf = new Float64Array(6);
  private binState: 'approach' | 'grab' | 'lift' | 'transport' | 'release' = 'approach';
  private grabSteps = 0;
  private est = defaultEst();
  private noise: PerceptionNoiseConfig = { posStdM: 0, velStdMs: 0 };
  private avgInferenceMs = 0;
  private lastInferenceMs = 0;
  private samples = 0;

  loadGenome(_g: DigitalDnaGenome): void {}
  exportGenome(): DigitalDnaGenome | null { return null; }
  setPerceptionNoise(n: PerceptionNoiseConfig): void { this.noise = { ...n }; }

  resetMemory(): void {
    this.est = defaultEst();
    this.avgInferenceMs = 0;
    this.lastInferenceMs = 0;
    this.samples = 0;
    this.resetEpisode();
  }

  resetEpisode(): void {
    this.binState = 'approach';
    this.grabSteps = 0;
  }

  resetSubskill(): void {
    this.resetEpisode();
  }

  act(obs: AgentObservation, _dt: number): AgentAction {
    const t0 = performance.now();
    let action: AgentAction;

    if (obs.scenario === 'baseball') {
      const enc = encodeBaseballSpatioPhysicalObs(obs, this.est.spinAccelY, this.obsBuf, this.noise);
      const contacted = (obs.extra.contactDetected ?? 0) > 0.5;
      const loom = this.obsBuf[10];
      const prox = this.obsBuf[11];
      const shouldGrab = contacted || loom > 0.22 || (enc.tti < 0.085 && prox > 0.28);

      this.out[0] = contacted ? -0.22 : 0.05;
      this.out[1] = 0.0;
      this.out[2] = contacted ? 0.05 : -0.02;
      this.out[3] = contacted ? -0.45 : 0.0;
      this.out[4] = -0.35;
      this.out[5] = shouldGrab ? 1.0 : -0.88;
      this.out[6] = shouldGrab ? 0.48 : -0.25;
      this.out[7] = shouldGrab ? 0.72 : -0.20;

      action = decodeBaseballMotorReadout(obs, this.out, SHARED_GAINS, this.est.spinAccelY, this.torqueBuf, {
        projY: enc.projY,
        projZ: enc.projZ
      });
    } else {
      const binAnchor = encodeBinSortingObs(obs, this.obsBuf, this.noise);
      const horizAlignB = this.obsBuf[9];
      const pocketAlignB = this.obsBuf[10];
      const horizAlignT = this.obsBuf[11];
      const partsNorm = this.obsBuf[13];
      const liftedBlue = this.obsBuf[17] > 0.5;

      if (this.binState === 'approach') {
        if (pocketAlignB > 0.58) {
          this.binState = 'grab';
          this.grabSteps = 0;
        }
      } else if (this.binState === 'grab') {
        this.grabSteps += 1;
        if (this.grabSteps > 55 && partsNorm >= 0.33) this.binState = 'lift';
        else if (this.grabSteps > 140 && partsNorm < 0.17) this.binState = 'approach';
      } else if (this.binState === 'lift') {
        if (liftedBlue || obs.eePos[2] > 0.445) this.binState = 'transport';
      } else if (this.binState === 'transport') {
        if (horizAlignT > 0.62) this.binState = 'release';
      }

      if (this.binState === 'approach') this.out.set([0, 0, horizAlignB > 0.55 ? -0.35 : 0.38, -1.0, 0, -0.88, -0.25, -0.20]);
      else if (this.binState === 'grab') this.out.set([0, 0, -0.38, -1.0, 0, 0.94, 0.40, 0.65]);
      else if (this.binState === 'lift') this.out.set([0, 0, 0.72, -1.0, 0, 0.96, 0.45, 0.70]);
      else if (this.binState === 'transport') this.out.set([0, 0, 0.55, 1.0, 0, 0.96, 0.45, 0.70]);
      else this.out.set([0, 0, -0.05, 1.0, 0, -0.92, -0.35, -0.25]);

      action = decodeBinSortingMotorReadout(obs, this.out, SHARED_GAINS, this.torqueBuf, binAnchor);
    }

    const dtMs = performance.now() - t0;
    this.lastInferenceMs = dtMs;
    this.samples += 1;
    this.avgInferenceMs += (dtMs - this.avgInferenceMs) / this.samples;
    return action;
  }

  onTrialEnd(_d: PhysicalDiscrepancy): void {}
  onUserFeedback(_s: NeuromodulationSignal): void {}

  getFootprintStats(): FootprintStats {
    return {
      name: this.name,
      shortName: 'Classical FSM',
      kind: this.kind,
      totalDofs: 21,
      armDofs: 6,
      handDofs: 15,
      paramCount: 0,
      sizeKB: 0,
      flopsPerStep: 850,
      flopsPerSec500Hz: 850 * 500,
      avgInferenceMs: Number(this.avgInferenceMs.toFixed(4)),
      lastInferenceMs: Number(this.lastInferenceMs.toFixed(4)),
      oneShotCapable: false,
      latencyInjectionMs: 0
    };
  }

  getInternalState(): AgentInternalState {
    return {
      neuronActivity: Array.from(this.out, (v) => Number(v.toFixed(3))),
      memoryTrace: [0, 0, 0, 0, 0, 0, 0, 0],
      neuromodLevel: 0,
      estimatedPhysics: { ...this.est },
      adaptationCount: 0,
      userHintsApplied: 0
    };
  }
}

// ============================================================================
// 2. Converged Heavy MLP-256 (DAgger / BC: 18->256->256->8, 72.7K, 284 KB)
//    Supports 2-Skill Bin-C Decluttering (clear_red_mlp256.bin)
// ============================================================================
export class HeavyMlp256Agent implements BaseAgent {
  public readonly kind: AgentKind = 'heavy_mlp256';
  public readonly name = 'Heavy MLP-256 (DAgger, 72.7K, 284 KB)';

  private weightsMain: Float32Array | null = null;
  private weightsClear: Float32Array | null = null;
  private loadedScenario: ScenarioId | null = null;
  private obsBuf = new Float32Array(18);
  private h0 = new Float32Array(256);
  private h1 = new Float32Array(256);
  private out = new Float32Array(8);
  private torqueBuf = new Float64Array(6);
  private est = defaultEst();
  private noise: PerceptionNoiseConfig = { posStdM: 0, velStdMs: 0 };
  private avgInferenceMs = 0;
  private lastInferenceMs = 0;
  private samples = 0;

  async preload(scenario: ScenarioId): Promise<void> {
    const key = scenario === 'bin_sorting' ? 'bin_sorting' : 'baseball';
    this.weightsMain = await fetchFloat32Weights(`${key}_mlp256.bin`);
    if (key === 'bin_sorting') {
      this.weightsClear = await fetchFloat32Weights('clear_red_mlp256.bin');
    }
    this.loadedScenario = scenario;
  }

  loadGenome(_g: DigitalDnaGenome): void {}
  exportGenome(): DigitalDnaGenome | null { return null; }
  setPerceptionNoise(n: PerceptionNoiseConfig): void { this.noise = { ...n }; }

  resetMemory(): void {
    this.est = defaultEst();
    this.avgInferenceMs = 0;
    this.lastInferenceMs = 0;
    this.samples = 0;
  }

  resetEpisode(): void {}
  resetSubskill(): void {}

  private forward(w: Float32Array): void {
    // Layout: W0(256*18), b0(256), W1(256*256), b1(256), W2(8*256), b2(8)
    const w0Off = 0;
    const b0Off = 256 * 18;
    const w1Off = b0Off + 256;
    const b1Off = w1Off + 256 * 256;
    const w2Off = b1Off + 256;
    const b2Off = w2Off + 8 * 256;

    for (let i = 0; i < 256; i++) {
      let s = w[b0Off + i];
      const r = w0Off + i * 18;
      for (let j = 0; j < 18; j++) s += w[r + j] * this.obsBuf[j];
      this.h0[i] = Math.tanh(s);
    }
    for (let i = 0; i < 256; i++) {
      let s = w[b1Off + i];
      const r = w1Off + i * 256;
      for (let j = 0; j < 256; j++) s += w[r + j] * this.h0[j];
      this.h1[i] = Math.tanh(s);
    }
    for (let o = 0; o < 8; o++) {
      let s = w[b2Off + o];
      const r = w2Off + o * 256;
      for (let j = 0; j < 256; j++) s += w[r + j] * this.h1[j];
      this.out[o] = Math.tanh(s);
    }
  }

  act(obs: AgentObservation, _dt: number): AgentAction {
    const t0 = performance.now();
    const useClear = obs.scenario === 'bin_sorting' && (obs.extra.subskill ?? 0) > 0.5;
    const w = useClear ? (this.weightsClear ?? this.weightsMain) : this.weightsMain;
    if (!w || this.loadedScenario !== obs.scenario) {
      return neutralFallbackAction(obs, this.torqueBuf);
    }

    let action: AgentAction;
    if (obs.scenario === 'baseball') {
      const enc = encodeBaseballSpatioPhysicalObs(obs, this.est.spinAccelY, this.obsBuf, this.noise);
      this.forward(w);
      action = decodeBaseballMotorReadout(obs, this.out, SHARED_GAINS, this.est.spinAccelY, this.torqueBuf, {
        projY: enc.projY,
        projZ: enc.projZ
      });
    } else {
      const enc = encodeBinSortingObs(obs, this.obsBuf, this.noise);
      this.forward(w);
      action = decodeBinSortingMotorReadout(obs, this.out, SHARED_GAINS, this.torqueBuf, enc);
    }

    const dtMs = performance.now() - t0;
    this.lastInferenceMs = dtMs;
    this.samples += 1;
    this.avgInferenceMs += (dtMs - this.avgInferenceMs) / this.samples;
    return action;
  }

  onTrialEnd(d: PhysicalDiscrepancy): void {
    if (d.scenario === 'baseball' && typeof d.observedSpinAccelY === 'number') {
      this.est.spinAccelY = Number(clamp(d.observedSpinAccelY * 0.95, -10, 10).toFixed(3));
    }
  }
  onUserFeedback(_s: NeuromodulationSignal): void {}

  getFootprintStats(): FootprintStats {
    return {
      name: this.name,
      shortName: 'Heavy MLP-256',
      kind: this.kind,
      totalDofs: 21,
      armDofs: 6,
      handDofs: 15,
      paramCount: 72_712,
      sizeKB: 284.03,
      flopsPerStep: 144_384,
      flopsPerSec500Hz: 144_384 * 500,
      avgInferenceMs: Number((this.avgInferenceMs || 0.037).toFixed(4)),
      lastInferenceMs: Number((this.lastInferenceMs || 0.037).toFixed(4)),
      oneShotCapable: false,
      latencyInjectionMs: 0
    };
  }

  getInternalState(): AgentInternalState {
    return {
      neuronActivity: Array.from(this.out, (v) => Number(v.toFixed(3))),
      memoryTrace: [0, 0, 0, 0, 0, 0, 0, 0],
      neuromodLevel: 0,
      estimatedPhysics: { ...this.est },
      adaptationCount: 0,
      userHintsApplied: 0
    };
  }
}

// ============================================================================
// 3. Converged Heavy LSTM-128 (DAgger / Seq-BC: LSTM 18->128 + Head 8, 76.8K, 300 KB)
//    Supports 2-Skill Bin-C Decluttering (clear_red_lstm128.bin)
// ============================================================================
export class HeavyLstm128Agent implements BaseAgent {
  public readonly kind: AgentKind = 'heavy_lstm128';
  public readonly name = 'Heavy LSTM-128 (DAgger, 76.8K, 300 KB)';

  private weightsMain: Float32Array | null = null;
  private weightsClear: Float32Array | null = null;
  private loadedScenario: ScenarioId | null = null;
  private obsBuf = new Float32Array(18);
  private h = new Float32Array(128);
  private hNext = new Float32Array(128);
  private c = new Float32Array(128);
  private out = new Float32Array(8);
  private torqueBuf = new Float64Array(6);
  private est = defaultEst();
  private noise: PerceptionNoiseConfig = { posStdM: 0, velStdMs: 0 };
  private avgInferenceMs = 0;
  private lastInferenceMs = 0;
  private samples = 0;

  async preload(scenario: ScenarioId): Promise<void> {
    const key = scenario === 'bin_sorting' ? 'bin_sorting' : 'baseball';
    this.weightsMain = await fetchFloat32Weights(`${key}_lstm128.bin`);
    if (key === 'bin_sorting') {
      this.weightsClear = await fetchFloat32Weights('clear_red_lstm128.bin');
    }
    this.loadedScenario = scenario;
  }

  loadGenome(_g: DigitalDnaGenome): void {}
  exportGenome(): DigitalDnaGenome | null { return null; }
  setPerceptionNoise(n: PerceptionNoiseConfig): void { this.noise = { ...n }; }

  resetMemory(): void {
    this.est = defaultEst();
    this.avgInferenceMs = 0;
    this.lastInferenceMs = 0;
    this.samples = 0;
    this.resetEpisode();
  }

  resetEpisode(): void {
    this.h.fill(0);
    this.c.fill(0);
  }

  resetSubskill(): void {
    this.h.fill(0);
    this.c.fill(0);
  }

  private forward(w: Float32Array): void {
    // Layout: Wih(512*18), Whh(512*128), bih(512), bhh(512), Wo(8*128), bo(8)
    const H = 128;
    const wihOff = 0;
    const whhOff = 4 * H * 18;
    const bihOff = whhOff + 4 * H * H;
    const bhhOff = bihOff + 4 * H;
    const woOff = bhhOff + 4 * H;
    const boOff = woOff + 8 * H;

    for (let k = 0; k < H; k++) {
      let gi = w[bihOff + k] + w[bhhOff + k];
      let gf = w[bihOff + H + k] + w[bhhOff + H + k];
      let gg = w[bihOff + 2 * H + k] + w[bhhOff + 2 * H + k];
      let go = w[bihOff + 3 * H + k] + w[bhhOff + 3 * H + k];

      const ri = wihOff + k * 18;
      const rf = wihOff + (H + k) * 18;
      const rg = wihOff + (2 * H + k) * 18;
      const ro = wihOff + (3 * H + k) * 18;
      for (let j = 0; j < 18; j++) {
        const x = this.obsBuf[j];
        gi += w[ri + j] * x;
        gf += w[rf + j] * x;
        gg += w[rg + j] * x;
        go += w[ro + j] * x;
      }

      const hi = whhOff + k * H;
      const hf = whhOff + (H + k) * H;
      const hg = whhOff + (2 * H + k) * H;
      const ho = whhOff + (3 * H + k) * H;
      for (let j = 0; j < H; j++) {
        const hj = this.h[j];
        gi += w[hi + j] * hj;
        gf += w[hf + j] * hj;
        gg += w[hg + j] * hj;
        go += w[ho + j] * hj;
      }

      const cNext = sigmoid(gf) * this.c[k] + sigmoid(gi) * Math.tanh(gg);
      this.c[k] = cNext;
      this.hNext[k] = sigmoid(go) * Math.tanh(cNext);
    }
    this.h.set(this.hNext);

    for (let o = 0; o < 8; o++) {
      let s = w[boOff + o];
      const r = woOff + o * H;
      for (let j = 0; j < H; j++) s += w[r + j] * this.h[j];
      this.out[o] = Math.tanh(s);
    }
  }

  act(obs: AgentObservation, _dt: number): AgentAction {
    const t0 = performance.now();
    const useClear = obs.scenario === 'bin_sorting' && (obs.extra.subskill ?? 0) > 0.5;
    const w = useClear ? (this.weightsClear ?? this.weightsMain) : this.weightsMain;
    if (!w || this.loadedScenario !== obs.scenario) {
      return neutralFallbackAction(obs, this.torqueBuf);
    }

    let action: AgentAction;
    if (obs.scenario === 'baseball') {
      const enc = encodeBaseballSpatioPhysicalObs(obs, this.est.spinAccelY, this.obsBuf, this.noise);
      this.forward(w);
      action = decodeBaseballMotorReadout(obs, this.out, SHARED_GAINS, this.est.spinAccelY, this.torqueBuf, {
        projY: enc.projY,
        projZ: enc.projZ
      });
    } else {
      const enc = encodeBinSortingObs(obs, this.obsBuf, this.noise);
      this.forward(w);
      action = decodeBinSortingMotorReadout(obs, this.out, SHARED_GAINS, this.torqueBuf, enc);
    }

    const dtMs = performance.now() - t0;
    this.lastInferenceMs = dtMs;
    this.samples += 1;
    this.avgInferenceMs += (dtMs - this.avgInferenceMs) / this.samples;
    return action;
  }

  onTrialEnd(d: PhysicalDiscrepancy): void {
    if (d.scenario === 'baseball' && typeof d.observedSpinAccelY === 'number') {
      this.est.spinAccelY = Number(clamp(d.observedSpinAccelY * 0.95, -10, 10).toFixed(3));
    }
  }
  onUserFeedback(_s: NeuromodulationSignal): void {}

  getFootprintStats(): FootprintStats {
    return {
      name: this.name,
      shortName: 'Heavy LSTM-128',
      kind: this.kind,
      totalDofs: 21,
      armDofs: 6,
      handDofs: 15,
      paramCount: 76_808,
      sizeKB: 300.03,
      flopsPerStep: 151_552,
      flopsPerSec500Hz: 151_552 * 500,
      avgInferenceMs: Number((this.avgInferenceMs || 0.102).toFixed(4)),
      lastInferenceMs: Number((this.lastInferenceMs || 0.102).toFixed(4)),
      oneShotCapable: false,
      latencyInjectionMs: 0
    };
  }

  getInternalState(): AgentInternalState {
    return {
      neuronActivity: Array.from(this.out, (v) => Number(v.toFixed(3))),
      memoryTrace: Array.from(this.h.slice(0, 8), (v) => Number(v.toFixed(3))),
      neuromodLevel: 0,
      estimatedPhysics: { ...this.est },
      adaptationCount: 0,
      userHintsApplied: 0
    };
  }
}

// ============================================================================
// 4 & 5. Remote PyTorch Generative Baselines via Vite Middleware:
//        - ACT Transformer (3.12M, 12.21 MB, 38.4 MFLOPs): 0 ms Ideal / 4 ms Real CPU
//        - 1D-UNet Diffusion (1.74M, 6.80 MB, 165 MFLOPs): 0 ms Ideal / 14 ms Real CPU
// ============================================================================
export class RemoteGenerativeAgent implements BaseAgent {
  public readonly kind: AgentKind;
  public readonly name: string;

  private readonly modelKey: 'act_tf' | 'diffusion1d';
  private readonly histLen: number;
  private readonly execHorizon: number;
  private readonly delaySteps: number;
  private readonly reportedLatencyMs: number;
  private readonly paramCount: number;
  private readonly sizeKB: number;
  private readonly flopsPerStep: number;
  private readonly shortName: string;

  private obsBuf = new Float32Array(18);
  private out = new Float32Array(8);
  private torqueBuf = new Float64Array(6);
  private hist: number[][] = [];
  private activeChunk: number[][] = [];
  private activeIdx = 0;
  private pending: { deliverAt: number; chunk: number[][] } | null = null;
  private stepCount = 0;
  private nextQueryStep = 0;
  private est = defaultEst();
  private noise: PerceptionNoiseConfig = { posStdM: 0, velStdMs: 0 };
  private lastServerInferMs = 0;
  private bridgeAvailable = true;

  constructor(variant: 'act_tf_0ms' | 'act_tf_cpu' | 'diffusion_0ms' | 'diffusion_cpu') {
    this.kind = variant;
    if (variant === 'act_tf_0ms' || variant === 'act_tf_cpu') {
      this.modelKey = 'act_tf';
      this.histLen = 8;
      this.execHorizon = 8;
      this.delaySteps = variant === 'act_tf_cpu' ? 2 : 0; // 4 ms = 2 ticks @ 500 Hz
      this.reportedLatencyMs = variant === 'act_tf_cpu' ? 4.0 : 0.0;
      this.paramCount = 3_124_808;
      this.sizeKB = 12_206.28;
      this.flopsPerStep = 38_400_000;
      this.shortName = variant === 'act_tf_cpu' ? 'ACT (4 ms CPU)' : 'ACT (0 ms Ideal)';
      this.name =
        variant === 'act_tf_cpu'
          ? 'ACT Transformer (3.12M, 12.2 MB, 4 ms CPU)'
          : 'ACT Transformer (3.12M, 12.2 MB, 0 ms Ideal)';
    } else {
      this.modelKey = 'diffusion1d';
      this.histLen = 4;
      this.execHorizon = 16;
      this.delaySteps = variant === 'diffusion_cpu' ? 7 : 0; // 14 ms = 7 ticks @ 500 Hz
      this.reportedLatencyMs = variant === 'diffusion_cpu' ? 14.0 : 0.0;
      this.paramCount = 1_741_576;
      this.sizeKB = 6_803.03;
      this.flopsPerStep = 165_000_000;
      this.shortName = variant === 'diffusion_cpu' ? 'Diffusion (14 ms CPU)' : 'Diffusion (0 ms Ideal)';
      this.name =
        variant === 'diffusion_cpu'
          ? '1D-UNet Diffusion (1.74M, 6.8 MB, 14 ms CPU)'
          : '1D-UNet Diffusion (1.74M, 6.8 MB, 0 ms Ideal)';
    }
  }

  async preload(_scenario: ScenarioId): Promise<void> {
    if (typeof window === 'undefined') return;
    try {
      const res = await fetch('/api/heavy-policy/health');
      const data = await res.json();
      this.bridgeAvailable = Boolean(data?.ok);
    } catch {
      this.bridgeAvailable = false;
    }
  }

  loadGenome(_g: DigitalDnaGenome): void {}
  exportGenome(): DigitalDnaGenome | null { return null; }
  setPerceptionNoise(n: PerceptionNoiseConfig): void { this.noise = { ...n }; }

  resetMemory(): void {
    this.est = defaultEst();
    this.resetEpisode();
  }

  resetEpisode(): void {
    this.hist = [];
    this.activeChunk = [];
    this.activeIdx = 0;
    this.pending = null;
    this.stepCount = 0;
    this.nextQueryStep = 0;
    this.out.fill(0);
  }

  resetSubskill(): void {
    this.resetEpisode();
  }

  private async queryBridge(task: string, paddedHist: number[][]): Promise<number[][] | null> {
    if (!this.bridgeAvailable || typeof window === 'undefined') return null;
    try {
      const res = await fetch('/api/heavy-policy/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ task, model: this.modelKey, hist: paddedHist })
      });
      if (!res.ok) return null;
      const data = await res.json();
      if (typeof data.inferMs === 'number') this.lastServerInferMs = data.inferMs;
      return Array.isArray(data.chunk) ? data.chunk : null;
    } catch {
      this.bridgeAvailable = false;
      return null;
    }
  }

  async actAsync(obs: AgentObservation, _dt: number): Promise<AgentAction> {
    let baseAnchor: { projY: number; projZ: number } | undefined;
    let binAnchor: { visBluePos: [number, number, number]; visTargetPos: [number, number, number] } | undefined;
    if (obs.scenario === 'baseball') {
      const enc = encodeBaseballSpatioPhysicalObs(obs, this.est.spinAccelY, this.obsBuf, this.noise);
      baseAnchor = { projY: enc.projY, projZ: enc.projZ };
    } else {
      binAnchor = encodeBinSortingObs(obs, this.obsBuf, this.noise);
    }

    this.hist.push(Array.from(this.obsBuf));
    if (this.hist.length > this.histLen) this.hist.shift();

    if (this.stepCount >= this.nextQueryStep && this.pending === null) {
      const padded = [...this.hist];
      while (padded.length < this.histLen) padded.unshift(padded[0]);
      const useClear = obs.scenario === 'bin_sorting' && (obs.extra.subskill ?? 0) > 0.5;
      const taskKey = useClear ? 'clear_red' : obs.scenario === 'bin_sorting' ? 'bin_sorting' : 'baseball';
      const chunk = await this.queryBridge(taskKey, padded);
      if (chunk && chunk.length > 0) {
        if (this.delaySteps <= 0) {
          this.activeChunk = chunk;
          this.activeIdx = 0;
        } else {
          this.pending = { deliverAt: this.stepCount + this.delaySteps, chunk };
        }
      }
      this.nextQueryStep = this.stepCount + Math.max(this.execHorizon, this.delaySteps);
    }

    if (this.pending && this.stepCount >= this.pending.deliverAt) {
      this.activeChunk = this.pending.chunk;
      this.activeIdx = 0;
      this.pending = null;
    }

    if (this.activeChunk.length > 0) {
      const row = this.activeChunk[Math.min(this.activeIdx, this.activeChunk.length - 1)];
      this.activeIdx += 1;
      for (let i = 0; i < 8; i++) this.out[i] = row[i];
    } else {
      this.out.set(obs.scenario === 'baseball' ? [0, 0, 0, 0, -0.25, -0.8, 0, 0] : [0, 0, 0.35, -1.0, 0, -0.8, 0, 0]);
    }
    this.stepCount += 1;

    return obs.scenario === 'baseball'
      ? decodeBaseballMotorReadout(obs, this.out, SHARED_GAINS, this.est.spinAccelY, this.torqueBuf, baseAnchor)
      : decodeBinSortingMotorReadout(obs, this.out, SHARED_GAINS, this.torqueBuf, binAnchor);
  }

  act(obs: AgentObservation, _dt: number): AgentAction {
    // Synchronous fallback uses latest cached chunk row
    if (obs.scenario === 'baseball') {
      const enc = encodeBaseballSpatioPhysicalObs(obs, this.est.spinAccelY, this.obsBuf, this.noise);
      return decodeBaseballMotorReadout(obs, this.out, SHARED_GAINS, this.est.spinAccelY, this.torqueBuf, {
        projY: enc.projY,
        projZ: enc.projZ
      });
    }
    const enc = encodeBinSortingObs(obs, this.obsBuf, this.noise);
    return decodeBinSortingMotorReadout(obs, this.out, SHARED_GAINS, this.torqueBuf, enc);
  }

  onTrialEnd(d: PhysicalDiscrepancy): void {
    if (d.scenario === 'baseball' && typeof d.observedSpinAccelY === 'number') {
      this.est.spinAccelY = Number(clamp(d.observedSpinAccelY * 0.95, -10, 10).toFixed(3));
    }
  }
  onUserFeedback(_s: NeuromodulationSignal): void {}

  getFootprintStats(): FootprintStats {
    const queryHz = this.modelKey === 'act_tf' ? 500 / 8 : 500 / 16;
    return {
      name: this.name,
      shortName: this.shortName,
      kind: this.kind,
      totalDofs: 21,
      armDofs: 6,
      handDofs: 15,
      paramCount: this.paramCount,
      sizeKB: this.sizeKB,
      flopsPerStep: this.flopsPerStep,
      flopsPerSec500Hz: Math.round(this.flopsPerStep * queryHz),
      avgInferenceMs: this.reportedLatencyMs > 0 ? this.reportedLatencyMs : Number((this.lastServerInferMs || 0).toFixed(2)),
      lastInferenceMs: Number((this.lastServerInferMs || this.reportedLatencyMs).toFixed(2)),
      oneShotCapable: false,
      latencyInjectionMs: this.reportedLatencyMs
    };
  }

  getInternalState(): AgentInternalState {
    return {
      neuronActivity: Array.from(this.out, (v) => Number(v.toFixed(3))),
      memoryTrace: [0, 0, 0, 0, 0, 0, 0, 0],
      neuromodLevel: 0,
      estimatedPhysics: { ...this.est },
      adaptationCount: 0,
      userHintsApplied: 0
    };
  }
}

// ============================================================================
// 6. Matched-Budget Standard MLP (Table 3: 18->64->64->8, 5,896p, 23.0 KB)
// ============================================================================
export class StandardMlp59kAgent implements BaseAgent {
  public readonly kind: AgentKind = 'standard_mlp';
  public readonly name = 'Standard MLP (Table 3, 5.9K, 23.0 KB)';

  private weights: Float32Array | null = null;
  private loadedScenario: ScenarioId | null = null;
  private obsBuf = new Float32Array(18);
  private h1 = new Float32Array(64);
  private h2 = new Float32Array(64);
  private out = new Float32Array(8);
  private torqueBuf = new Float64Array(6);
  private est = defaultEst();
  private noise: PerceptionNoiseConfig = { posStdM: 0, velStdMs: 0 };
  private avgInferenceMs = 0;
  private lastInferenceMs = 0;
  private samples = 0;

  async preload(scenario: ScenarioId): Promise<void> {
    const key = scenario === 'bin_sorting' ? 'bin_sorting' : 'baseball';
    this.weights = await fetchFloat32Weights(`${key}_standard_mlp.bin`);
    this.loadedScenario = scenario;
  }

  loadGenome(_g: DigitalDnaGenome): void {}
  exportGenome(): DigitalDnaGenome | null { return null; }
  setPerceptionNoise(n: PerceptionNoiseConfig): void { this.noise = { ...n }; }
  resetMemory(): void { this.est = defaultEst(); this.avgInferenceMs = 0; this.lastInferenceMs = 0; this.samples = 0; }
  resetEpisode(): void {}
  resetSubskill(): void {}

  act(obs: AgentObservation, _dt: number): AgentAction {
    const t0 = performance.now();
    const w = this.weights;
    if (!w || this.loadedScenario !== obs.scenario) return neutralFallbackAction(obs, this.torqueBuf);

    let baseAnchor: { projY: number; projZ: number } | undefined;
    let binAnchor: { visBluePos: [number, number, number]; visTargetPos: [number, number, number] } | undefined;
    if (obs.scenario === 'baseball') {
      const enc = encodeBaseballSpatioPhysicalObs(obs, this.est.spinAccelY, this.obsBuf, this.noise);
      baseAnchor = { projY: enc.projY, projZ: enc.projZ };
    } else {
      binAnchor = encodeBinSortingObs(obs, this.obsBuf, this.noise);
    }

    const d0 = 18, d1 = 64, d2 = 64, d3 = 8;
    const w1Off = 0, b1Off = d1 * d0;
    const w2Off = b1Off + d1, b2Off = w2Off + d2 * d1;
    const w3Off = b2Off + d2, b3Off = w3Off + d3 * d2;

    for (let i = 0; i < d1; i++) {
      let s = w[b1Off + i]; const r = w1Off + i * d0;
      for (let j = 0; j < d0; j++) s += w[r + j] * this.obsBuf[j];
      this.h1[i] = Math.tanh(s);
    }
    for (let i = 0; i < d2; i++) {
      let s = w[b2Off + i]; const r = w2Off + i * d1;
      for (let j = 0; j < d1; j++) s += w[r + j] * this.h1[j];
      this.h2[i] = Math.tanh(s);
    }
    for (let o = 0; o < d3; o++) {
      let s = w[b3Off + o]; const r = w3Off + o * d2;
      for (let j = 0; j < d2; j++) s += w[r + j] * this.h2[j];
      this.out[o] = Math.tanh(s);
    }

    const action = obs.scenario === 'baseball'
      ? decodeBaseballMotorReadout(obs, this.out, SHARED_GAINS, this.est.spinAccelY, this.torqueBuf, baseAnchor)
      : decodeBinSortingMotorReadout(obs, this.out, SHARED_GAINS, this.torqueBuf, binAnchor);

    const dtMs = performance.now() - t0;
    this.lastInferenceMs = dtMs;
    this.samples += 1;
    this.avgInferenceMs += (dtMs - this.avgInferenceMs) / this.samples;
    return action;
  }

  onTrialEnd(d: PhysicalDiscrepancy): void {
    if (d.scenario === 'baseball' && typeof d.observedSpinAccelY === 'number') {
      this.est.spinAccelY = Number(clamp(d.observedSpinAccelY * 0.95, -10, 10).toFixed(3));
    }
  }
  onUserFeedback(_s: NeuromodulationSignal): void {}

  getFootprintStats(): FootprintStats {
    return {
      name: this.name,
      shortName: 'Std MLP (5.9K)',
      kind: this.kind,
      totalDofs: 21,
      armDofs: 6,
      handDofs: 15,
      paramCount: 5_896,
      sizeKB: 23.03,
      flopsPerStep: 12_296,
      flopsPerSec500Hz: 12_296 * 500,
      avgInferenceMs: Number((this.avgInferenceMs || 0.014).toFixed(4)),
      lastInferenceMs: Number((this.lastInferenceMs || 0.014).toFixed(4)),
      oneShotCapable: false,
      latencyInjectionMs: 0
    };
  }

  getInternalState(): AgentInternalState {
    return {
      neuronActivity: Array.from(this.out, (v) => Number(v.toFixed(3))),
      memoryTrace: [0, 0, 0, 0, 0, 0, 0, 0],
      neuromodLevel: 0,
      estimatedPhysics: { ...this.est },
      adaptationCount: 0,
      userHintsApplied: 0
    };
  }
}

// ============================================================================
// 7. Matched-Budget Compact GRU (Table 3: 18->12 GRU->8, 1,220p, 4.77 KB)
// ============================================================================
export class CompactGruAgent implements BaseAgent {
  public readonly kind: AgentKind = 'compact_gru';
  public readonly name = 'Compact GRU (Table 3, 1.22K, 4.77 KB)';

  private weights: Float32Array | null = null;
  private loadedScenario: ScenarioId | null = null;
  private obsBuf = new Float32Array(18);
  private h = new Float32Array(12);
  private z = new Float32Array(12);
  private r = new Float32Array(12);
  private out = new Float32Array(8);
  private torqueBuf = new Float64Array(6);
  private est = defaultEst();
  private noise: PerceptionNoiseConfig = { posStdM: 0, velStdMs: 0 };
  private avgInferenceMs = 0;
  private lastInferenceMs = 0;
  private samples = 0;

  async preload(scenario: ScenarioId): Promise<void> {
    const key = scenario === 'bin_sorting' ? 'bin_sorting' : 'baseball';
    this.weights = await fetchFloat32Weights(`${key}_compact_gru.bin`);
    this.loadedScenario = scenario;
  }

  loadGenome(_g: DigitalDnaGenome): void {}
  exportGenome(): DigitalDnaGenome | null { return null; }
  setPerceptionNoise(n: PerceptionNoiseConfig): void { this.noise = { ...n }; }
  resetMemory(): void { this.est = defaultEst(); this.avgInferenceMs = 0; this.lastInferenceMs = 0; this.samples = 0; this.resetEpisode(); }
  resetEpisode(): void { this.h.fill(0); }
  resetSubskill(): void { this.h.fill(0); }

  act(obs: AgentObservation, _dt: number): AgentAction {
    const t0 = performance.now();
    const w = this.weights;
    if (!w || this.loadedScenario !== obs.scenario) return neutralFallbackAction(obs, this.torqueBuf);

    let baseAnchor: { projY: number; projZ: number } | undefined;
    let binAnchor: { visBluePos: [number, number, number]; visTargetPos: [number, number, number] } | undefined;
    if (obs.scenario === 'baseball') {
      const enc = encodeBaseballSpatioPhysicalObs(obs, this.est.spinAccelY, this.obsBuf, this.noise);
      baseAnchor = { projY: enc.projY, projZ: enc.projZ };
    } else {
      binAnchor = encodeBinSortingObs(obs, this.obsBuf, this.noise);
    }

    const I = 18, H = 12, stride = I + H, gateBlock = H * stride + H;
    const zW = 0, zB = H * stride;
    for (let i = 0; i < H; i++) {
      let s = w[zB + i]; const row = zW + i * stride;
      for (let j = 0; j < I; j++) s += w[row + j] * this.obsBuf[j];
      for (let j = 0; j < H; j++) s += w[row + I + j] * this.h[j];
      this.z[i] = sigmoid(s);
    }
    const rW = gateBlock, rB = gateBlock + H * stride;
    for (let i = 0; i < H; i++) {
      let s = w[rB + i]; const row = rW + i * stride;
      for (let j = 0; j < I; j++) s += w[row + j] * this.obsBuf[j];
      for (let j = 0; j < H; j++) s += w[row + I + j] * this.h[j];
      this.r[i] = sigmoid(s);
    }
    const nW = 2 * gateBlock, nB = 2 * gateBlock + H * stride;
    for (let i = 0; i < H; i++) {
      let s = w[nB + i]; const row = nW + i * stride;
      for (let j = 0; j < I; j++) s += w[row + j] * this.obsBuf[j];
      for (let j = 0; j < H; j++) s += w[row + I + j] * (this.r[j] * this.h[j]);
      this.h[i] = (1 - this.z[i]) * this.h[i] + this.z[i] * Math.tanh(s);
    }
    const oW = 3 * gateBlock, oB = oW + 8 * H;
    for (let o = 0; o < 8; o++) {
      let s = w[oB + o]; const row = oW + o * H;
      for (let j = 0; j < H; j++) s += w[row + j] * this.h[j];
      this.out[o] = Math.tanh(s);
    }

    const action = obs.scenario === 'baseball'
      ? decodeBaseballMotorReadout(obs, this.out, SHARED_GAINS, this.est.spinAccelY, this.torqueBuf, baseAnchor)
      : decodeBinSortingMotorReadout(obs, this.out, SHARED_GAINS, this.torqueBuf, binAnchor);

    const dtMs = performance.now() - t0;
    this.lastInferenceMs = dtMs;
    this.samples += 1;
    this.avgInferenceMs += (dtMs - this.avgInferenceMs) / this.samples;
    return action;
  }

  onTrialEnd(d: PhysicalDiscrepancy): void {
    if (d.scenario === 'baseball' && typeof d.observedSpinAccelY === 'number') {
      this.est.spinAccelY = Number(clamp(d.observedSpinAccelY * 0.95, -10, 10).toFixed(3));
    }
  }
  onUserFeedback(_s: NeuromodulationSignal): void {}

  getFootprintStats(): FootprintStats {
    return {
      name: this.name,
      shortName: 'Compact GRU (1.2K)',
      kind: this.kind,
      totalDofs: 21,
      armDofs: 6,
      handDofs: 15,
      paramCount: 1_220,
      sizeKB: 4.77,
      flopsPerStep: 3_096,
      flopsPerSec500Hz: 3_096 * 500,
      avgInferenceMs: Number((this.avgInferenceMs || 0.005).toFixed(4)),
      lastInferenceMs: Number((this.lastInferenceMs || 0.005).toFixed(4)),
      oneShotCapable: false,
      latencyInjectionMs: 0
    };
  }

  getInternalState(): AgentInternalState {
    return {
      neuronActivity: Array.from(this.out, (v) => Number(v.toFixed(3))),
      memoryTrace: Array.from(this.h.slice(0, 8), (v) => Number(v.toFixed(3))),
      neuromodLevel: 0,
      estimatedPhysics: { ...this.est },
      adaptationCount: 0,
      userHintsApplied: 0
    };
  }
}
