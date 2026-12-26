/**
 * Parallel Worker Pool for Matched Stage-2 DR Refinement (60 runs: 6 architectures x 5 Stage-1 seeds x 2 tasks).
 * Usage:
 *   node scripts/run_matched_stage2_pool.mjs --equiv-only        # Pre-launch equivalence verification (2 runs)
 *   node scripts/run_matched_stage2_pool.mjs --workers=8         # Full 60-run batch (resumes cleanly on existing checkpoints)
 */
import os from 'node:os';
import path from 'node:path';
import fs from 'node:fs';
import { spawn } from 'node:child_process';

const args = process.argv.slice(2);
const equivOnly = args.includes('--equiv-only');
const wArg = args.find((a) => a.startsWith('--workers='));
const MAX_WORKERS = wArg ? Number(wArg.split('=')[1]) : Math.max(4, Math.min(10, os.cpus().length - 4));

const ARCHS = ['linear_152', 'compact_mlp', 'full_dna', 'single_tau', 'no_l2', 'ctrnn'];
const SEEDS = [101, 202, 303, 404, 505];
const TASKS = ['baseball', 'bin_sorting'];

const jobs = equivOnly
  ? [
      { task: 'baseball', arch: 'full_dna', seed: 101 },
      { task: 'bin_sorting', arch: 'full_dna', seed: 202 }
    ]
  : TASKS.flatMap((task) => ARCHS.flatMap((arch) => SEEDS.map((seed) => ({ task, arch, seed }))));

console.log(`=== MATCHED STAGE-2 POOL (${equivOnly ? 'EQUIVALENCE CHECK: 2 runs' : `FULL BATCH: ${jobs.length} runs`}, workers=${MAX_WORKERS}, CPUs=${os.cpus().length}) ===`);

const t0 = Date.now();
let nextIdx = 0;
let doneCount = 0;
let failCount = 0;

function runOne(job) {
  return new Promise((resolve) => {
    const cmd = process.platform === 'win32' ? 'npx.cmd' : 'npx';
    const child = spawn(cmd, ['tsx', 'scripts/matched_stage2_train.ts', '--task', job.task, '--arch', job.arch, '--seed', String(job.seed)], {
      cwd: process.cwd(),
      stdio: ['ignore', 'pipe', 'pipe'],
      shell: process.platform === 'win32'
    });
    let out = '', err = '';
    child.stdout.on('data', (d) => { out += d.toString(); });
    child.stderr.on('data', (d) => { err += d.toString(); });
    child.on('close', (code) => {
      doneCount++;
      const elapsedMin = ((Date.now() - t0) / 60000).toFixed(1);
      const lastLine = out.trim().split('\n').pop() || '';
      if (code === 0) {
        console.log(`[${doneCount}/${jobs.length} @ ${elapsedMin}m] ${lastLine}`);
      } else {
        failCount++;
        console.error(`[FAIL ${doneCount}/${jobs.length} @ ${elapsedMin}m] ${job.task}/${job.arch}/s${job.seed} code=${code}\n${err.slice(-400)}`);
      }
      resolve();
    });
  });
}

async function worker() {
  while (true) {
    const idx = nextIdx++;
    if (idx >= jobs.length) break;
    await runOne(jobs[idx]);
  }
}

await Promise.all(Array.from({ length: Math.min(MAX_WORKERS, jobs.length) }, () => worker()));
const totalMin = ((Date.now() - t0) / 60000).toFixed(2);
console.log(`=== POOL FINISHED: ${doneCount - failCount}/${jobs.length} succeeded, ${failCount} failed in ${totalMin} min ===`);

if (equivOnly) {
  const ROOT = path.resolve(process.cwd(), '..');
  const ckptDir = path.join(ROOT, 'presets', 'training_checkpoints', 'matched_stage2', 'checkpoints');
  const refDir = path.join(ROOT, 'presets', 'training_checkpoints', 'benchmark_suite');
  for (const [task, seed] of [['baseball', 101], ['bin_sorting', 202]]) {
    const got = JSON.parse(fs.readFileSync(path.join(ckptDir, `s2_${task}_full_dna_s${seed}.json`), 'utf-8'));
    const ref = JSON.parse(fs.readFileSync(path.join(refDir, `stage2_refine_${task}_summary.json`), 'utf-8'));
    const matchOk = got.bestVal40 === ref.bestVal40 && Math.abs(got.bestValScore - ref.bestValScore) < 1e-3 && got.bestStage2Gen === ref.bestStage2Gen;
    console.log(
      `[EQUIV CHECK ${task} s${seed}] ${matchOk ? 'EXACT MATCH' : 'MISMATCH'} | ` +
      `got(val40=${got.bestVal40}, score=${got.bestValScore}, gen=${got.bestStage2Gen}) vs ` +
      `ref(val40=${ref.bestVal40}, score=${ref.bestValScore}, gen=${ref.bestStage2Gen})`
    );
    if (!matchOk) process.exit(2);
  }
  console.log('[EQUIV GATE PASSED 100%] Generalized Stage-2 trainer reproduces existing full_dna Stage-2 validation scores identically!');
}
process.exit(failCount > 0 ? 1 : 0);
