import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';

const WEB_DIR = process.cwd();
const OUT_DIR = path.resolve(WEB_DIR, '..', 'presets', 'training_checkpoints', 'round3_final');
fs.mkdirSync(OUT_DIR, { recursive: true });

const jobs = [];
for (const task of ['baseball', 'bin_sorting']) {
  for (const shard of ['posthoc', 'single_tau_101', 'single_tau_202', 'single_tau_303', 'ctrnn_101', 'ctrnn_202', 'ctrnn_303', 'no_l2']) {
    jobs.push({ task, shard });
  }
}

const CONCURRENCY = 10;
let nextIdx = 0;
let doneCount = 0;

function runOne(job) {
  return new Promise((resolve, reject) => {
    const t0 = Date.now();
    const p = spawn('npx.cmd', ['tsx', 'scripts/jcde_round3_ablations.ts', `--task=${job.task}`, `--shard=${job.shard}`, '--gens=35'], {
      cwd: WEB_DIR,
      shell: true,
      stdio: ['ignore', 'pipe', 'pipe']
    });
    let out = '', err = '';
    p.stdout.on('data', (d) => { out += d; });
    p.stderr.on('data', (d) => { err += d; });
    p.on('close', (code) => {
      const sec = ((Date.now() - t0) / 1000).toFixed(1);
      doneCount++;
      if (code === 0) {
        console.log(`[${doneCount}/${jobs.length} | ${sec}s] ${out.trim()}`);
        resolve();
      } else {
        console.error(`[FAIL ${job.task}/${job.shard}] ${err}`);
        reject(new Error(`Failed ${job.task}/${job.shard} (${code})`));
      }
    });
  });
}

async function worker() {
  while (nextIdx < jobs.length) {
    const j = jobs[nextIdx++];
    await runOne(j);
  }
}

await Promise.all(Array.from({ length: CONCURRENCY }, () => worker()));

// Merge shards with exact paired McNemar p-values vs. Full DNA!
function logFact(n) { let s = 0; for (let i = 2; i <= n; i++) s += Math.log(i); return s; }
function logChoose(n, k) { return k < 0 || k > n ? -Infinity : logFact(n) - logFact(k) - logFact(n - k); }
function exactMcNemarP(a, b) {
  let b10 = 0, b01 = 0;
  for (let i = 0; i < a.length; i++) { if (a[i] && !b[i]) b10++; else if (!a[i] && b[i]) b01++; }
  const n = b10 + b01;
  if (n === 0) return 1.0;
  const kMin = Math.min(b10, b01);
  let tail = 0;
  for (let k = 0; k <= kMin; k++) tail += Math.exp(logChoose(n, k) - n * Math.log(2));
  return Number(Math.min(1, 2 * tail).toExponential(2));
}

for (const task of ['baseball', 'bin_sorting']) {
  const ph = JSON.parse(fs.readFileSync(path.join(OUT_DIR, `shard_${task}_posthoc.json`), 'utf-8'));
  const noL2 = JSON.parse(fs.readFileSync(path.join(OUT_DIR, `shard_${task}_no_l2.json`), 'utf-8'));
  const load3 = (prefix) => [101, 202, 303].map((s) => {
    const raw = JSON.parse(fs.readFileSync(path.join(OUT_DIR, `shard_${task}_${prefix}_${s}.json`), 'utf-8'));
    const pNom = exactMcNemarP(ph.fullNomPass, raw.nomPass);
    const pDr = exactMcNemarP(ph.fullDrPass, raw.drPass);
    const { nomPass, drPass, ...clean } = raw;
    return { ...clean, pNomVsFull: pNom, pDrVsFull: pDr };
  });
  const summarize3 = (runs) => {
    const mean = (arr) => Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(1));
    const sd = (arr) => { const m = arr.reduce((a, b) => a + b, 0) / arr.length; return Number(Math.sqrt(arr.reduce((a, b) => a + (b - m) ** 2, 0) / arr.length).toFixed(1)); };
    const best = [...runs].sort((a, b) => (b.valOk - a.valOk) || (b.valScore - a.valScore))[0];
    return {
      runs, valSelectedBest: best,
      meanNomPct: mean(runs.map((r) => r.nomPct)), sdNomPct: sd(runs.map((r) => r.nomPct)),
      meanNomE: mean(runs.map((r) => r.nomE)),
      meanDrPct: mean(runs.map((r) => r.drPct)), sdDrPct: sd(runs.map((r) => r.drPct)),
      meanDrE: mean(runs.map((r) => r.drE))
    };
  };
  const merged = {
    generatedAt: new Date().toISOString(),
    task, nUnseen: 100,
    posthocAblations_n100: ph.posthocAblations_n100,
    fromScratchSingleTau_3seed_n100: summarize3(load3('single_tau')),
    matchedCtrnn712p_3seed_n100: summarize3(load3('ctrnn')),
    l2QuantizationCoDesign_n100: { l2_regularized: ph.l2_regularized, no_l2_lambda0: noL2 }
  };
  fs.writeFileSync(path.join(OUT_DIR, `round3_ablation_${task}.json`), JSON.stringify(merged, null, 2));
  console.log(`\n=== MERGED ${task.toUpperCase()} ===`);
  console.log('  Single-tau 3-seed:', `${merged.fromScratchSingleTau_3seed_n100.meanNomPct}±${merged.fromScratchSingleTau_3seed_n100.sdNomPct}% Nom (best ${merged.fromScratchSingleTau_3seed_n100.valSelectedBest.nomPct}%, ${merged.fromScratchSingleTau_3seed_n100.valSelectedBest.nomE}J) | ${merged.fromScratchSingleTau_3seed_n100.meanDrPct}±${merged.fromScratchSingleTau_3seed_n100.sdDrPct}% DR (best ${merged.fromScratchSingleTau_3seed_n100.valSelectedBest.drPct}%, ${merged.fromScratchSingleTau_3seed_n100.valSelectedBest.drE}J)`);
  console.log('  CTRNN 712p 3-seed:', `${merged.matchedCtrnn712p_3seed_n100.meanNomPct}±${merged.matchedCtrnn712p_3seed_n100.sdNomPct}% Nom (best ${merged.matchedCtrnn712p_3seed_n100.valSelectedBest.nomPct}%, ${merged.matchedCtrnn712p_3seed_n100.valSelectedBest.nomE}J) | ${merged.matchedCtrnn712p_3seed_n100.meanDrPct}±${merged.matchedCtrnn712p_3seed_n100.sdDrPct}% DR (best ${merged.matchedCtrnn712p_3seed_n100.valSelectedBest.drPct}%, ${merged.matchedCtrnn712p_3seed_n100.valSelectedBest.drE}J)`);
  console.log('  L2 vs No-L2:', `L2(maxW=${merged.l2QuantizationCoDesign_n100.l2_regularized.maxW}, err=${merged.l2QuantizationCoDesign_n100.l2_regularized.maxWeightQuantErr}, MAE=${merged.l2QuantizationCoDesign_n100.l2_regularized.readoutMae500Hz}, W8=${merged.l2QuantizationCoDesign_n100.l2_regularized.w8a32.nomPct}%/${merged.l2QuantizationCoDesign_n100.l2_regularized.w8a32.drPct}%) vs No-L2(maxW=${noL2.maxW}, err=${noL2.maxWeightQuantErr}, MAE=${noL2.readoutMae500Hz}, FP32=${noL2.fp32.nomPct}%/${noL2.fp32.drPct}% -> W8=${noL2.w8a32.nomPct}%/${noL2.w8a32.drPct}%)`);
}
process.exit(0);
