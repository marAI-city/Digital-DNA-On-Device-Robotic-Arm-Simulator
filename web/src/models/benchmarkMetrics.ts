import type { AgentKind, FootprintStats, ModelComparisonRow } from '../types';

export function formatCount(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)} M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} K`;
  return `${Math.round(n)}`;
}

export function formatFlops(flops: number): string {
  if (flops >= 1e12) return `${(flops / 1e12).toFixed(2)} TFLOPs`;
  if (flops >= 1e9) return `${(flops / 1e9).toFixed(2)} GFLOPs`;
  if (flops >= 1e6) return `${(flops / 1e6).toFixed(2)} MFLOPs`;
  if (flops >= 1e3) return `${(flops / 1e3).toFixed(2)} KFLOPs`;
  return `${Math.round(flops)} FLOPs`;
}

export function formatSizeKB(kb: number): string {
  if (kb >= 1024 * 1024) return `${(kb / (1024 * 1024)).toFixed(2)} GB`;
  if (kb >= 1024) return `${(kb / 1024).toFixed(1)} MB`;
  return `${kb.toFixed(2)} KB`;
}

export function formatReductionPct(dnaVal: number, baseVal: number): number {
  if (baseVal <= 0) return 0;
  const pct = (1 - dnaVal / baseVal) * 100;
  if (pct <= 0) return 0;
  if (pct >= 99.99999) return 99.99999;
  if (pct > 99.999) return Number(pct.toFixed(5));
  if (pct > 99.9) return Number(pct.toFixed(4));
  return Number(pct.toFixed(2));
}

export function buildModelComparisonTable(
  dnaStats: FootprintStats,
  allStats: FootprintStats[],
  liveMetrics?: Partial<
    Record<
      AgentKind,
      { trial1ErrorCm: number; trial2ErrorCm: number; trial2EnergyJ: number; trial2HandEnergyJ: number }
    >
  >
): ModelComparisonRow[] {
  return allStats.map((st) => {
    const isSelf = st.kind === 'digital_dna';
    const live = liveMetrics?.[st.kind];
    return {
      kind: st.kind,
      name: st.name,
      shortName: st.shortName,
      paramCount: st.paramCount,
      sizeKB: st.sizeKB,
      flopsPerStep: st.flopsPerStep,
      flopsPerSec500Hz: st.flopsPerSec500Hz,
      latencyMs: st.avgInferenceMs > 0 ? st.avgInferenceMs : st.latencyInjectionMs || 0.006,
      oneShotCapable: st.oneShotCapable,
      paramReductionPct: isSelf ? 0 : formatReductionPct(dnaStats.paramCount, st.paramCount),
      sizeReductionPct: isSelf ? 0 : formatReductionPct(dnaStats.sizeKB, st.sizeKB),
      flopsReductionPct: isSelf ? 0 : formatReductionPct(dnaStats.flopsPerStep, st.flopsPerStep),
      paramCompressionX: isSelf ? 1 : Number((st.paramCount / Math.max(1, dnaStats.paramCount)).toFixed(1)),
      flopsSpeedupX: isSelf ? 1 : Number((st.flopsPerStep / Math.max(1, dnaStats.flopsPerStep)).toFixed(1)),
      trial1ErrorCm: live?.trial1ErrorCm,
      trial2ErrorCm: live?.trial2ErrorCm,
      trial2EnergyJ: live?.trial2EnergyJ,
      trial2HandEnergyJ: live?.trial2HandEnergyJ
    };
  });
}
