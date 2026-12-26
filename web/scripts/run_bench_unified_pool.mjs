/**
 * Parallel 10-worker pool runner for JCDE Digital DNA Benchmark Suite P0-2 + P1-1:
 *   - 7 learnable models x 5 independent seeds (101,202,303,404,505) x 2 tasks = 70 training runs
 *   - Plus 2 zero_const runs (0 training rollouts) = 72 shards total
 * Automatically skips already-completed shards (resumable), logs live ETA,
 * and aggregates all results into presets/training_checkpoints/benchmark_suite/p0_common_trainer_summary.json
 * with sample SD (N-1), 95% Wilson CIs, and V_val-only model selection (NEVER test-set selection!).
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';

const ROOT = path.resolve(process.cwd(), '..');
const REV_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'benchmark_suite');
const SHARD_DIR = path.join(REV_DIR, 'p0_shards');
fs.mkdirSync(SHARD_DIR, { recursive: true });

const TASKS = ['baseball', 'bin_sorting'];
const ARCHS = ['full_dna', 'single_tau', 'ctrnn', 'no_l2', 'compact_mlp', 'compact_gru', 'linear_152'];
const SEEDS = [101, 202, 303, 404, 505];
const MAX_WORKERS = Number(process.env.R1_WORKERS || 10);

const jobs = [];
for (const task of TASKS) {
  jobs.push({ task, arch: 'zero_const', seed: 0, outFile: path.join(SHARD_DIR, `shard_${task}_zero_const.json`) });
  for (const arch of ARCHS) {
    for (const seed of SEEDS) {
      jobs.push({ task, arch, seed, outFile: path.join(SHARD_DIR, `shard_${task}_${arch}_s${seed}.json`) });
    }
  }
}

const pending = jobs.filter((j) => !fs.existsSync(j.outFile));
console.log(`=== UNIFIED COMPACT BENCHMARK POOL: ${jobs.length} total shards (${pending.length} pending, ${MAX_WORKERS} workers) ===`);

let nextIdx = 0, doneCount = jobs.length - pending.length;
const tStart = Date.now();

function runJob(job) {
  return new Promise((resolve, reject) => {
    const args = ['tsx', 'scripts/benchmark_suite_common_trainer.ts', '--task', job.task, '--arch', job.arch, '--seed', String(job.seed)];
    const child = spawn('npx', args, { cwd: process.cwd(), shell: true, stdio: ['ignore', 'pipe', 'pipe'] });
    let stdout = '', stderr = '';
    child.stdout.on('data', (d) => { stdout += d.toString(); });
    child.stderr.on('data', (d) => { stderr += d.toString(); });
    child.on('close', (code) => {
      if (code === 0) {
        doneCount++;
        const line = stdout.trim().split('\n').pop() || '';
        const elapsedMin = ((Date.now() - tStart) / 60000).toFixed(1);
        console.log(`[${doneCount}/${jobs.length} | ${elapsedMin}m] ${line}`);
        resolve();
      } else {
        console.error(`[FAIL ${job.task}/${job.arch}/s${job.seed}] code=${code}\n${stderr.slice(-600)}`);
        reject(new Error(`Shard failed: ${job.task}/${job.arch}/s${job.seed}`));
      }
    });
  });
}

async function worker() {
  while (nextIdx < pending.length) {
    const job = pending[nextIdx++];
    await runJob(job);
  }
}

await Promise.all(Array.from({ length: Math.min(MAX_WORKERS, Math.max(1, pending.length)) }, () => worker()));

// ============================================================================
// Aggregate strictly by V_val (NEVER test set!) + Sample SD (N-1)!
// ============================================================================
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const sampleSd = (a) => {
  if (a.length < 2) return 0;
  const m = mean(a);
  return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / (a.length - 1));
};

const summary = {
  generatedAt: new Date().toISOString(),
  protocol: 'Digital DNA Benchmark Suite Unified Common Trainer (3,240 rollouts/run, V_val-only model selection, fresh n=100 held-out test)',
  seeds: SEEDS,
  tasks: {}
};

for (const task of TASKS) {
  const taskOut = {
    zero_const: JSON.parse(fs.readFileSync(path.join(SHARD_DIR, `shard_${task}_zero_const.json`), 'utf-8')),
    architectures: {}
  };
  for (const arch of ARCHS) {
    const runs = SEEDS.map((s) => JSON.parse(fs.readFileSync(path.join(SHARD_DIR, `shard_${task}_${arch}_s${s}.json`), 'utf-8')));
    // Select winning seed STRICTLY by V_val (valFinalNom.ok, then bestValScore) — ZERO test peeking!
    const sortedByVal = [...runs].sort((a, b) =>
      (b.bestValOk - a.bestValOk) || (b.bestValScore - a.bestValScore)
    );
    const valWinner = sortedByVal[0];

    const nomPcts = runs.map((r) => r.testNom.pct);
    const drPcts = runs.map((r) => r.testDr.pct);
    const nomEs = runs.map((r) => r.testNom.meanE);
    const drEs = runs.map((r) => r.testDr.meanE);
    const valPcts = runs.map((r) => r.valFinalNom.pct);

    const archEntry = {
      paramDim: runs[0].paramDim,
      perSeed: runs.map((r) => ({
        seed: r.trainSeed,
        bestGen: r.bestGen,
        valOk20: r.bestValOk,
        valScore: r.bestValScore,
        valNomPct: r.valFinalNom.pct,
        valDrPct: r.valFinalDr.pct,
        testNomPct: r.testNom.pct,
        testNomE: r.testNom.meanE,
        testDrPct: r.testDr.pct,
        testDrE: r.testDr.meanE,
        quantSummary: r.quantAudit ? {
          maxW: r.quantAudit.maxW,
          maxWeightQuantErr: r.quantAudit.maxWeightQuantErr,
          readoutMae500Hz: r.quantAudit.readoutMae500Hz,
          readoutMaxDev: r.quantAudit.readoutMaxDev,
          fp32NomPct: r.quantAudit.fp32TestNom.pct,
          fp32DrPct: r.quantAudit.fp32TestDr.pct,
          w8NomPct: r.quantAudit.w8a32TestNom.pct,
          w8DrPct: r.quantAudit.w8a32TestDr.pct
        } : null
      })),
      valMeanPct: Number(mean(valPcts).toFixed(1)),
      valSampleSdPct: Number(sampleSd(valPcts).toFixed(1)),
      testNomMeanPct: Number(mean(nomPcts).toFixed(1)),
      testNomSampleSdPct: Number(sampleSd(nomPcts).toFixed(1)),
      testNomMeanE: Number(mean(nomEs).toFixed(2)),
      testDrMeanPct: Number(mean(drPcts).toFixed(1)),
      testDrSampleSdPct: Number(sampleSd(drPcts).toFixed(1)),
      testDrMeanE: Number(mean(drEs).toFixed(2)),
      valSelectedSeed: valWinner.trainSeed,
      valSelectedTestNomPct: valWinner.testNom.pct,
      valSelectedTestNomCI: valWinner.testNom.ci,
      valSelectedTestNomE: valWinner.testNom.meanE,
      valSelectedTestDrPct: valWinner.testDr.pct,
      valSelectedTestDrCI: valWinner.testDr.ci,
      valSelectedTestDrE: valWinner.testDr.meanE
    };

    if (arch === 'full_dna' || arch === 'no_l2') {
      const qs = runs.map((r) => r.quantAudit);
      archEntry.quantMean = {
        maxWMean: Number(mean(qs.map((q) => q.maxW)).toFixed(4)),
        maxWSampleSd: Number(sampleSd(qs.map((q) => q.maxW)).toFixed(4)),
        maxWeightErrMean: Number(mean(qs.map((q) => q.maxWeightQuantErr)).toFixed(5)),
        mae500HzMean: Number(mean(qs.map((q) => q.readoutMae500Hz)).toFixed(5)),
        mae500HzSampleSd: Number(sampleSd(qs.map((q) => q.readoutMae500Hz)).toFixed(5)),
        maxDevMean: Number(mean(qs.map((q) => q.readoutMaxDev)).toFixed(5)),
        fp32NomMean: Number(mean(qs.map((q) => q.fp32TestNom.pct)).toFixed(1)),
        w8NomMean: Number(mean(qs.map((q) => q.w8a32TestNom.pct)).toFixed(1)),
        fp32DrMean: Number(mean(qs.map((q) => q.fp32TestDr.pct)).toFixed(1)),
        w8DrMean: Number(mean(qs.map((q) => q.w8a32TestDr.pct)).toFixed(1))
      };
    }

    // Export V_val-selected Full DNA genome into benchmark_suite/ (never overwriting legacy presets/)
    if (arch === 'full_dna' && valWinner.genome) {
      fs.writeFileSync(
        path.join(REV_DIR, `dna_${task}_final_val_selected.json`),
        JSON.stringify(valWinner.genome, null, 2)
      );
    }
    taskOut.architectures[arch] = archEntry;
  }
  summary.tasks[task] = taskOut;
}

const outSummary = path.join(REV_DIR, 'p0_common_trainer_summary.json');
fs.writeFileSync(outSummary, JSON.stringify(summary, null, 2));
console.log(`\n=== SAVED UNIFIED P0 SUMMARY -> ${outSummary} ===`);
for (const task of TASKS) {
  console.log(`\n--- ${task.toUpperCase()} (n=100 fresh unseen test, 5 seeds, Sample SD N-1) ---`);
  const zc = summary.tasks[task].zero_const;
  console.log(`  zero_output      | Test Nom=${zc.zero_output.testNom.pct}% | Test DR=${zc.zero_output.testDr.pct}%`);
  console.log(`  neutral_constant | Test Nom=${zc.neutral_constant.testNom.pct}% | Test DR=${zc.neutral_constant.testDr.pct}%`);
  for (const arch of ARCHS) {
    const a = summary.tasks[task].architectures[arch];
    console.log(
      `  ${arch.padEnd(16)} | ValSel(s${a.valSelectedSeed})=${a.valSelectedTestNomPct}%/${a.valSelectedTestDrPct}%DR | ` +
      `5-seed Mean±SD: Nom=${a.testNomMeanPct}±${a.testNomSampleSdPct}% DR=${a.testDrMeanPct}±${a.testDrSampleSdPct}%`
    );
  }
}
process.exit(0);
