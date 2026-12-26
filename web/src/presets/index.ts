import type { DigitalDnaGenome, ScenarioId } from '../types';
import baseballGenome from '../../../presets/training_checkpoints/benchmark_suite/dna_baseball_final_val_selected.json';
import binSortingGenome from '../../../presets/training_checkpoints/benchmark_suite/dna_bin_sorting_final_val_selected.json';
import clearRedGenome from '../../../presets/training_checkpoints/benchmark_suite/dna_clear_red_binC_final_val_selected.json';
import sloshGenome from '../../../presets/dna_slosh_cup.json';
import curlingGenome from '../../../presets/dna_curling.json';

export const CLEAR_RED_BINC_GENOME: DigitalDnaGenome = clearRedGenome as DigitalDnaGenome;

export const PRESET_GENOMES: Record<ScenarioId, DigitalDnaGenome> = {
  baseball: baseballGenome as DigitalDnaGenome,
  bin_sorting: binSortingGenome as DigitalDnaGenome,
  slosh_cup: sloshGenome as DigitalDnaGenome,
  curling: curlingGenome as DigitalDnaGenome
};

export function validateGenome(raw: unknown): { valid: boolean; error?: string; genome?: DigitalDnaGenome } {
  if (!raw || typeof raw !== 'object') {
    return { valid: false, error: 'Genome must be a valid JSON object.' };
  }
  const g = raw as Partial<DigitalDnaGenome>;
  if (g.schemaVersion !== '1.0.0') {
    return { valid: false, error: `Unsupported schemaVersion: ${String(g.schemaVersion)} (expected "1.0.0").` };
  }
  if (!g.topology || !g.weights || !g.priors || !g.plasticity || !g.controlGains) {
    return { valid: false, error: 'Missing required sections (topology, weights, priors, plasticity, controlGains).' };
  }
  const { inputDim, neuronCount, memDim, outputDim } = g.topology;
  if (
    !Number.isInteger(inputDim) ||
    !Number.isInteger(neuronCount) ||
    !Number.isInteger(memDim) ||
    !Number.isInteger(outputDim)
  ) {
    return { valid: false, error: 'Invalid topology dimensions.' };
  }
  const w = g.weights;
  const checks: [string, number[] | undefined, number][] = [
    ['W_phys', w.W_phys, neuronCount * inputDim],
    ['W_mem', w.W_mem, neuronCount * memDim],
    ['b_soma', w.b_soma, neuronCount],
    ['tau_m', w.tau_m, neuronCount],
    ['g_mod', w.g_mod, neuronCount],
    ['W_elig', w.W_elig, memDim * neuronCount],
    ['alpha_mem', w.alpha_mem, memDim],
    ['beta_mem', w.beta_mem, memDim],
    ['W_out', w.W_out, outputDim * neuronCount],
    ['b_out', w.b_out, outputDim]
  ];
  for (const [name, arr, expected] of checks) {
    if (!Array.isArray(arr) || arr.length !== expected) {
      return {
        valid: false,
        error: `Weight "${name}" length mismatch: got ${Array.isArray(arr) ? arr.length : 'invalid'}, expected ${expected}.`
      };
    }
  }
  return { valid: true, genome: g as DigitalDnaGenome };
}
