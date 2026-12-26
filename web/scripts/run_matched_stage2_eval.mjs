/**
 * Parallel Evaluation Orchestrator for Matched Stage-2 Frozen Checkpoints (PROTOCOL.md Section 3.2).
 * Launches strictly AFTER all 60 Stage-2 checkpoints exist!
 *   1. Verifies all 60 frozen checkpoints exist in presets/training_checkpoints/matched_stage2/checkpoints/
 *   2. Runs all 60 compact500 evaluations in parallel across CPU workers
 *   3. Runs heavy500 (T1 & T2), stress sweeps (linear_152, compact_mlp, full_dna, single_tau, heavy_mlp256, heavy_lstm128),
 *      and partial-observability visual dropout test (n=500) in parallel!
 */
import os from 'node:os';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';

const ROOT = path.resolve(process.cwd(), '..');
const CKPT_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'matched_stage2', 'checkpoints');
const ARCHS = ['linear_152', 'compact_mlp', 'full_dna', 'single_tau', 'no_l2', 'ctrnn'];
const SEEDS = [101, 202, 303, 404, 505];
const TASKS = ['baseball', 'bin_sorting'];

// Pre-flight check: ALL 60 checkpoints MUST be frozen first!
const missing = [];
for (const t of TASKS) for (const a of ARCHS) for (const s of SEEDS) {
  const fn = `s2_${t}_${a}_s${s}.json`;
  if (!fs.existsSync(path.join(CKPT_DIR, fn))) missing.push(fn);
}
if (missing.length > 0) {
  console.error(`ERROR: ${missing.length}/60 Stage-2 checkpoints missing! Freeze all 60 first: ${missing.slice(0, 5).join(', ')}`);
  process.exit(1);
}

const wArg = process.argv.find((a) => a.startsWith('--workers='));
const MAX_WORKERS = wArg ? Number(wArg.split('=')[1]) : Math.max(4, Math.min(12, os.cpus().length - 4));
const PY_ENV = process.env.PYTHON_BIN || '';

function runTask(label, tsxArgs) {
  return new Promise((resolve) => {
    const cmd = process.platform === 'win32' ? 'npx.cmd' : 'npx';
    const child = spawn(cmd, ['tsx', 'scripts/matched_stage2_eval.ts', ...tsxArgs], {
      cwd: process.cwd(),
      env: { ...process.env, ...(PY_ENV ? { PYTHON_BIN: PY_ENV } : {}) },
      stdio: ['ignore', 'pipe', 'pipe'],
      shell: process.platform === 'win32'
    });
    let out = '', err = '';
    child.stdout.on('data', (d) => { out += d.toString(); });
    child.stderr.on('data', (d) => { err += d.toString(); });
    child.on('close', (code) => {
      const tail = out.trim().split('\n').slice(-2).join(' | ');
      if (code === 0) console.log(`[OK] ${label} :: ${tail}`);
      else console.error(`[FAIL code=${code}] ${label}\n${err.slice(-500)}`);
      resolve(code === 0);
    });
  });
}

async function runPool(jobs, workers) {
  let idx = 0, ok = 0;
  await Promise.all(Array.from({ length: Math.min(workers, jobs.length) }, async () => {
    while (true) {
      const i = idx++;
      if (i >= jobs.length) break;
      const passed = await runTask(jobs[i].label, jobs[i].args);
      if (passed) ok++;
    }
  }));
  return ok;
}

const t0 = Date.now();
console.log(`=== PHASE 2.2: 60 FROZEN COMPACT MODELS x n=500 FRESH SEEDS (workers=${MAX_WORKERS}) ===`);
const compactJobs = TASKS.flatMap((t) => ARCHS.flatMap((a) => SEEDS.map((s) => ({
  label: `compact500:${t}/${a}/s${s}`,
  args: ['--mode', 'compact500', '--task', t, '--arch', a, '--seed', String(s)]
}))));
const ok1 = await runPool(compactJobs, MAX_WORKERS);
console.log(`--- Compact 500 done: ${ok1}/${compactJobs.length} in ${((Date.now() - t0) / 60000).toFixed(1)}m ---`);

console.log(`=== PHASE 2.2b + 2.3 + 2.4: HEAVY500 + STRESS SWEEPS + PARTIAL-OBS DROPOUT ===`);
// Run heavy500 sequentially on GPU (1 job at a time for clean CUDA memory) IN PARALLEL with CPU stress & dropout jobs!
const cpuJobs = [
  { label: 'dropout:n500', args: ['--mode', 'dropout'] },
  { label: 'stress:linear_152', args: ['--mode', 'stress', '--arch', 'linear_152'] },
  { label: 'stress:compact_mlp', args: ['--mode', 'stress', '--arch', 'compact_mlp'] },
  { label: 'stress:full_dna', args: ['--mode', 'stress', '--arch', 'full_dna'] },
  { label: 'stress:single_tau', args: ['--mode', 'stress', '--arch', 'single_tau'] },
  { label: 'stress:heavy_mlp256', args: ['--mode', 'stress', '--arch', 'heavy_mlp256'] },
  { label: 'stress:heavy_lstm128', args: ['--mode', 'stress', '--arch', 'heavy_lstm128'] },
];

const [okCpu, okHeavy] = await Promise.all([
  runPool(cpuJobs, Math.min(MAX_WORKERS, 7)),
  (async () => {
    const a = await runTask('heavy500:baseball', ['--mode', 'heavy500', '--task', 'baseball']);
    const b = await runTask('heavy500:bin_sorting', ['--mode', 'heavy500', '--task', 'bin_sorting']);
    return (a ? 1 : 0) + (b ? 1 : 0);
  })()
]);

const elapsed = ((Date.now() - t0) / 60000).toFixed(2);
console.log(`=== ALL PHASE 2 EVALUATIONS FINISHED in ${elapsed} min (compact=${ok1}/60, cpu=${okCpu}/${cpuJobs.length}, heavy=${okHeavy}/2) ===`);
process.exit(ok1 === 60 && okCpu === cpuJobs.length && okHeavy === 2 ? 0 : 1);
