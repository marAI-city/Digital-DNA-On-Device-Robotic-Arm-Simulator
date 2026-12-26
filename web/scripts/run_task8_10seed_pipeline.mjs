/**
 * Task 8 Priority 2: Resumable 10-Seed Matched-Budget Expansion Pipeline
 *
 * Adds 5 fresh independent training seeds [606, 707, 808, 909, 1010] alongside the
 * existing untouched 5 seeds [101, 202, 303, 404, 505] across all 6 compact architectures
 * x 2 tasks = 60 new runs (120 total runs across 10 seeds):
 *   Phase A: 60 Stage-1 runs via scripts/bench_common_trainer.ts (3,240 rollouts/run)
 *   Phase B: 60 Stage-2 runs via scripts/matched_stage2_train.ts (2,280 rollouts/run -> 5,520 total)
 *   Phase C: 60 Fresh n=500 held-out evals via scripts/matched_stage2_eval.ts --mode=compact500
 *            (strictly AFTER all 60 Stage-2 checkpoints are frozen!)
 *
 * Non-destructive: NEVER overwrites existing seed 101..505 shards/checkpoints/evals;
 * automatically skips any already-completed file so restarts resume cleanly.
 */
import os from 'node:os';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';

const ROOT = path.resolve(process.cwd(), '..');
const S1_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'benchmark_suite', 'p0_shards');
const S2_CKPT_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'matched_stage2', 'checkpoints');
const EVAL_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'matched_stage2', 'eval_shards');

const ARCHS = ['linear_152', 'compact_mlp', 'full_dna', 'single_tau', 'no_l2', 'ctrnn'];
const NEW_SEEDS = [606, 707, 808, 909, 1010];
const TASKS = ['baseball', 'bin_sorting'];

const wArg = process.argv.find((a) => a.startsWith('--workers='));
const MAX_WORKERS = wArg ? Number(wArg.split('=')[1]) : Math.max(4, Math.min(14, os.cpus().length - 4));

function runOne(label, tsxArgs) {
  return new Promise((resolve) => {
    const cmd = process.platform === 'win32' ? 'npx.cmd' : 'npx';
    const child = spawn(cmd, ['tsx', ...tsxArgs], {
      cwd: process.cwd(),
      stdio: ['ignore', 'pipe', 'pipe'],
      shell: process.platform === 'win32'
    });
    let out = '', err = '';
    child.stdout.on('data', (d) => { out += d.toString(); });
    child.stderr.on('data', (d) => { err += d.toString(); });
    child.on('close', (code) => {
      const tail = out.trim().split('\n').pop() || '';
      if (code === 0) resolve({ ok: true, label, tail });
      else resolve({ ok: false, label, tail: err.slice(-500) || tail, code });
    });
  });
}

async function runPool(phaseName, jobs, workers) {
  const pending = jobs.filter((j) => !fs.existsSync(j.outFile));
  const skipped = jobs.length - pending.length;
  console.log(`\n=== ${phaseName}: ${jobs.length} total (${skipped} done, ${pending.length} pending, workers=${workers}) ===`);
  if (pending.length === 0) return { ok: jobs.length, fail: 0 };
  const t0 = Date.now();
  let nextIdx = 0, done = skipped, fails = 0;
  await Promise.all(Array.from({ length: Math.min(workers, pending.length) }, async () => {
    while (true) {
      const i = nextIdx++;
      if (i >= pending.length) break;
      const j = pending[i];
      const res = await runOne(j.label, j.args);
      done++;
      const elapsedMin = ((Date.now() - t0) / 60000).toFixed(1);
      if (res.ok) {
        console.log(`[${phaseName} ${done}/${jobs.length} @ ${elapsedMin}m] ${res.tail}`);
      } else {
        fails++;
        console.error(`[FAIL ${phaseName} ${done}/${jobs.length} @ ${elapsedMin}m] ${j.label} code=${res.code}\n${res.tail}`);
      }
    }
  }));
  console.log(`=== ${phaseName} COMPLETE: ${jobs.length - fails}/${jobs.length} ok, ${fails} failed (${((Date.now() - t0) / 60000).toFixed(1)}m) ===`);
  return { ok: jobs.length - fails, fail: fails };
}

const tAll = Date.now();

// Interleave bin_sorting first (longer runs) so tail workers stay balanced!
const orderedTasks = ['bin_sorting', 'baseball'];

// Phase A: 60 Stage-1 runs
const s1Jobs = orderedTasks.flatMap((task) =>
  NEW_SEEDS.flatMap((seed) =>
    ARCHS.map((arch) => ({
      label: `S1:${task}/${arch}/s${seed}`,
      outFile: path.join(S1_DIR, `shard_${task}_${arch}_s${seed}.json`),
      args: ['scripts/bench_common_trainer.ts', '--task', task, '--arch', arch, '--seed', String(seed)]
    }))
  )
);
const rA = await runPool('STAGE-1 (60 new runs)', s1Jobs, MAX_WORKERS);
if (rA.fail > 0) process.exit(1);

// Phase B: 60 Stage-2 runs (strictly after Stage-1 finishes)
const s2Jobs = orderedTasks.flatMap((task) =>
  NEW_SEEDS.flatMap((seed) =>
    ARCHS.map((arch) => ({
      label: `S2:${task}/${arch}/s${seed}`,
      outFile: path.join(S2_CKPT_DIR, `s2_${task}_${arch}_s${seed}.json`),
      args: ['scripts/matched_stage2_train.ts', '--task', task, '--arch', arch, '--seed', String(seed)]
    }))
  )
);
const rB = await runPool('STAGE-2 (60 new runs)', s2Jobs, MAX_WORKERS);
if (rB.fail > 0) process.exit(2);

// Phase C: Verify ALL 120 frozen Stage-2 checkpoints exist, then run 60 fresh n=500 evals!
const allSeeds = [101, 202, 303, 404, 505, ...NEW_SEEDS];
const missingCkpt = [];
for (const t of TASKS) for (const a of ARCHS) for (const s of allSeeds) {
  if (!fs.existsSync(path.join(S2_CKPT_DIR, `s2_${t}_${a}_s${s}.json`))) missingCkpt.push(`s2_${t}_${a}_s${s}.json`);
}
if (missingCkpt.length > 0) {
  console.error(`FATAL: ${missingCkpt.length}/120 frozen Stage-2 checkpoints missing:`, missingCkpt.slice(0, 5));
  process.exit(3);
}

const evJobs = orderedTasks.flatMap((task) =>
  NEW_SEEDS.flatMap((seed) =>
    ARCHS.map((arch) => ({
      label: `EVAL500:${task}/${arch}/s${seed}`,
      outFile: path.join(EVAL_DIR, `eval500_${task}_${arch}_s${seed}.json`),
      args: ['scripts/matched_stage2_eval.ts', '--mode', 'compact500', '--task', task, '--arch', arch, '--seed', String(seed)]
    }))
  )
);
const rC = await runPool('EVAL-500 (60 new runs)', evJobs, MAX_WORKERS);
console.log(`\n=== TASK 8 PRIORITY 2 FINISHED in ${((Date.now() - tAll) / 60000).toFixed(1)} min (fail=${rC.fail}) ===`);
process.exit(rC.fail > 0 ? 4 : 0);
