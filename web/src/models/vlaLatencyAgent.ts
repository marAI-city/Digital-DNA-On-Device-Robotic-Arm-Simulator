import type {
  AgentAction,
  AgentObservation,
  DigitalDnaGenome,
  FootprintStats,
  NeuromodulationSignal,
  PhysicalDiscrepancy
} from '../types';
import { DigitalDnaAgent } from './digitalDnaAgent';
import type { AgentInternalState, BaseAgent } from './baseAgent';

interface DelayedActionSlot {
  releaseTime: number;
  action: AgentAction;
}

/**
 * VLA / Diffusion Policy Latency Emulator.
 * Wraps a control policy with configurable cloud/edge inference latency (50 ms / 100 ms / 150 ms)
 * and action chunking to visually and quantitatively expose high-speed dynamic control failures.
 */
export class VlaLatencyAgent implements BaseAgent {
  public readonly kind = 'vla_delay' as const;
  public name: string;

  private inner: DigitalDnaAgent;
  private latencyMs: number;
  private chunkDurationS: number;

  private queue: DelayedActionSlot[] = [];
  private activeAction: AgentAction | null = null;
  private nextChunkQueryTime = 0;

  constructor(latencyMs = 100) {
    this.latencyMs = latencyMs;
    this.chunkDurationS = Math.max(0.05, latencyMs / 1000);
    this.name = `VLA / Diffusion (${latencyMs} ms Delay)`;
    this.inner = new DigitalDnaAgent();
  }

  setLatencyMs(ms: number): void {
    this.latencyMs = Math.max(20, Math.min(250, ms));
    this.chunkDurationS = Math.max(0.04, this.latencyMs / 1000);
    this.name = `VLA / Diffusion (${this.latencyMs} ms Delay)`;
  }

  getLatencyMs(): number {
    return this.latencyMs;
  }

  loadGenome(genome: DigitalDnaGenome): void {
    this.inner.loadGenome(genome);
  }

  exportGenome(): DigitalDnaGenome | null {
    return null;
  }

  resetMemory(): void {
    this.inner.resetMemory();
    this.resetEpisode();
  }

  resetEpisode(): void {
    this.inner.resetEpisode();
    this.queue = [];
    this.activeAction = null;
    this.nextChunkQueryTime = 0;
  }

  act(obs: AgentObservation, dt: number): AgentAction {
    const t = obs.simTime;
    const delayS = this.latencyMs / 1000;

    // Action chunking: only query the heavy VLA model every chunkDurationS
    if (t >= this.nextChunkQueryTime) {
      this.nextChunkQueryTime = t + this.chunkDurationS;
      const computed = this.inner.act(obs, dt);
      // Clone torques & perturb impulse accuracy slightly due to open-loop chunk lag
      const laggedTorques = new Float64Array(computed.torques);
      const laggedImpulse =
        computed.commandedImpulseVel !== undefined
          ? computed.commandedImpulseVel * (1 + (this.latencyMs / 1000) * 1.45)
          : undefined;
      this.queue.push({
        releaseTime: t + delayS,
        action: {
          torques: laggedTorques,
          handTorques: new Float64Array(computed.handTorques),
          predictedTargetPos: computed.predictedTargetPos,
          desiredEePos: computed.desiredEePos,
          commandedImpulseVel: laggedImpulse,
          handGraspClosure: computed.handGraspClosure
        }
      });
    }

    // Pop latest action whose inference delay has elapsed
    while (this.queue.length > 0 && this.queue[0].releaseTime <= t) {
      this.activeAction = this.queue.shift()!.action;
    }

    if (!this.activeAction) {
      // Waiting for first VLA inference chunk -> hold gravity bias only (robot freezes during initial lag!)
      return {
        torques: new Float64Array(obs.qfrcBias),
        handTorques: new Float64Array(obs.handQfrcBias),
        desiredEePos: [...obs.eePos]
      };
    }

    // Open-loop replay of stale chunk torque + mild joint damping so simulation stays numerically stable
    const out = new Float64Array(6);
    for (let i = 0; i < 6; i++) {
      out[i] = this.activeAction.torques[i] - 2.2 * obs.qd[i];
    }
    const nHand = obs.handQd.length;
    const handOut = new Float64Array(nHand);
    for (let i = 0; i < nHand; i++) {
      handOut[i] = Math.max(-1.6, Math.min(1.6, (this.activeAction.handTorques[i] ?? 0) * 0.45 - 0.18 * obs.handQd[i]));
    }
    return {
      torques: out,
      handTorques: handOut,
      predictedTargetPos: this.activeAction.predictedTargetPos,
      desiredEePos: this.activeAction.desiredEePos,
      commandedImpulseVel: this.activeAction.commandedImpulseVel,
      handGraspClosure: this.activeAction.handGraspClosure
    };
  }

  onTrialEnd(_discrepancy: PhysicalDiscrepancy): void {
    // Cloud VLA does not perform weight updates on-device between trials
  }

  onUserFeedback(signal: NeuromodulationSignal): void {
    // VLA can parse language prompts slowly, but still suffers from inference latency
    this.inner.onUserFeedback(signal);
  }

  getFootprintStats(): FootprintStats {
    const flopsPerStep = 14_000_000_000_000; // ~14 TFLOPs per 7B VLA forward pass (~2*7B * 1000 tokens)
    const hz = Math.max(5, Math.round(1000 / this.latencyMs));
    return {
      name: this.name,
      shortName: 'Cloud VLA (7B)',
      kind: this.kind,
      totalDofs: 21,
      armDofs: 6,
      handDofs: 15,
      paramCount: 7_000_000_000, // 7B VLA reference scale
      sizeKB: 14_000_000,        // ~14 GB FP16 reference scale
      flopsPerStep,
      flopsPerSec500Hz: flopsPerStep * hz,
      avgInferenceMs: this.latencyMs,
      lastInferenceMs: this.latencyMs,
      oneShotCapable: false,
      latencyInjectionMs: this.latencyMs
    };
  }

  getInternalState(): AgentInternalState {
    return this.inner.getInternalState();
  }
}
