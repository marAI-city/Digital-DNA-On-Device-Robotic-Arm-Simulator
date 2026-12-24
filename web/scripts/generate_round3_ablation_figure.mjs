/**
 * Generates Task 2 Publication-Quality Ablation & L2 Quantization Co-Design Figure (300+ DPI)
 * designed for FULL-WIDTH vertically stacked JCDE single-column layout (0.94\textwidth):
 *   - figures/fig_ablation_A.png : n=100 Nominal vs. Severe-DR Accuracy & Energy across Ablations + Matched CTRNN
 *   - figures/fig_ablation_B.png : Expanded full-width paired bar charts for L2 (lambda>0) vs. No-L2 (lambda=0)
 *     (duplicate bottom summary table removed per Task 3; large >=11-12 pt print-equivalent labels).
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const ROOT = path.resolve(process.cwd(), '..');
const R3_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'round3_final');
const OUT_DIR = path.join(ROOT, 'overleaf_jcde_submission', 'figures');
fs.mkdirSync(OUT_DIR, { recursive: true });

const ab1 = JSON.parse(fs.readFileSync(path.join(R3_DIR, 'round3_ablation_baseball.json'), 'utf-8'));
const ab2 = JSON.parse(fs.readFileSync(path.join(R3_DIR, 'round3_ablation_bin_sorting.json'), 'utf-8'));

const mapY = (v, lo, hi, yBot, yTop) => yBot - ((v - lo) / (hi - lo)) * (yBot - yTop);

// ============================================================================
// Panel A: Dual-Task n=100 Ablations (Full-width landscape 940 x 430)
// ============================================================================
function buildAblationPanelASvg() {
  const W = 940, H = 435;
  const x0 = 76, x1 = 918, yTop = 28, yBot = 304;

  const groups = [
    {
      lbl1: 'Full DNA', lbl2: '(Dual-τ, M=8)',
      t1Nom: ab1.posthocAblations_n100.full_dna.nomPct, t1Dr: ab1.posthocAblations_n100.full_dna.drPct, t1E: ab1.posthocAblations_n100.full_dna.drE,
      t2Nom: ab2.posthocAblations_n100.full_dna.nomPct, t2Dr: ab2.posthocAblations_n100.full_dna.drPct, t2E: ab2.posthocAblations_n100.full_dna.drE
    },
    {
      lbl1: 'Single-τ', lbl2: '(Post-hoc)',
      t1Nom: ab1.posthocAblations_n100.posthoc_single_tau.nomPct, t1Dr: ab1.posthocAblations_n100.posthoc_single_tau.drPct, t1E: ab1.posthocAblations_n100.posthoc_single_tau.drE,
      t2Nom: ab2.posthocAblations_n100.posthoc_single_tau.nomPct, t2Dr: ab2.posthocAblations_n100.posthoc_single_tau.drPct, t2E: ab2.posthocAblations_n100.posthoc_single_tau.drE
    },
    {
      lbl1: 'Single-τ', lbl2: '(Scratch best)',
      t1Nom: ab1.fromScratchSingleTau_3seed_n100.valSelectedBest.nomPct, t1Dr: ab1.fromScratchSingleTau_3seed_n100.valSelectedBest.drPct, t1E: ab1.fromScratchSingleTau_3seed_n100.valSelectedBest.drE,
      t2Nom: ab2.fromScratchSingleTau_3seed_n100.valSelectedBest.nomPct, t2Dr: ab2.fromScratchSingleTau_3seed_n100.valSelectedBest.drPct, t2E: ab2.fromScratchSingleTau_3seed_n100.valSelectedBest.drE
    },
    {
      lbl1: 'CTRNN', lbl2: '(712p, no h)',
      t1Nom: ab1.matchedCtrnn712p_3seed_n100.valSelectedBest.nomPct, t1Dr: ab1.matchedCtrnn712p_3seed_n100.valSelectedBest.drPct, t1E: ab1.matchedCtrnn712p_3seed_n100.valSelectedBest.drE,
      t2Nom: ab2.matchedCtrnn712p_3seed_n100.valSelectedBest.nomPct, t2Dr: ab2.matchedCtrnn712p_3seed_n100.valSelectedBest.drPct, t2E: ab2.matchedCtrnn712p_3seed_n100.valSelectedBest.drE
    },
    {
      lbl1: 'Memory-less', lbl2: '(W_mem = 0)',
      t1Nom: ab1.posthocAblations_n100.posthoc_no_mem.nomPct, t1Dr: ab1.posthocAblations_n100.posthoc_no_mem.drPct, t1E: ab1.posthocAblations_n100.posthoc_no_mem.drE,
      t2Nom: ab2.posthocAblations_n100.posthoc_no_mem.nomPct, t2Dr: ab2.posthocAblations_n100.posthoc_no_mem.drPct, t2E: ab2.posthocAblations_n100.posthoc_no_mem.drE
    },
    {
      lbl1: 'Zero Elig.', lbl2: '(W_elig = 0)',
      t1Nom: ab1.posthocAblations_n100.posthoc_zero_elig.nomPct, t1Dr: ab1.posthocAblations_n100.posthoc_zero_elig.drPct, t1E: ab1.posthocAblations_n100.posthoc_zero_elig.drE,
      t2Nom: ab2.posthocAblations_n100.posthoc_zero_elig.nomPct, t2Dr: ab2.posthocAblations_n100.posthoc_zero_elig.drPct, t2E: ab2.posthocAblations_n100.posthoc_zero_elig.drE
    }
  ];

  let svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <rect width="${W}" height="${H}" fill="#ffffff"/>`;

  for (const yt of [0, 20, 40, 60, 80, 100]) {
    const yy = mapY(yt, 0, 108, yBot, yTop);
    svg += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x1}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1.2"/>`;
    svg += `<text x="${x0 - 10}" y="${(yy + 5).toFixed(1)}" text-anchor="end" font-size="15.5" fill="#334155">${yt}%</text>`;
  }

  const gw = (x1 - x0) / groups.length;
  svg += `<rect x="${x0 + 4}" y="${yTop}" width="${(gw - 8).toFixed(1)}" height="${yBot - yTop}" fill="#e0f2fe" opacity="0.5"/>`;

  const barW = 24;
  const gap = 5;
  const series = [
    { key: 't1Nom', col: '#0284c7', lbl: 'Task 1 Nominal' },
    { key: 't1Dr',  col: '#38bdf8', lbl: 'Task 1 Severe DR' },
    { key: 't2Nom', col: '#0f766e', lbl: 'Task 2 Nominal' },
    { key: 't2Dr',  col: '#34d399', lbl: 'Task 2 Severe DR' }
  ];

  groups.forEach((g, gi) => {
    const cx = x0 + (gi + 0.5) * gw;
    const totalW = series.length * barW + (series.length - 1) * gap;
    const bx0 = cx - totalW / 2;
    series.forEach((sr, si) => {
      const val = g[sr.key];
      const bx = bx0 + si * (barW + gap);
      const by = mapY(val, 0, 108, yBot, yTop);
      const bh = Math.max(2, yBot - by);
      svg += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW}" height="${bh.toFixed(1)}" rx="3" fill="${sr.col}"/>`;
      svg += `<text x="${(bx + barW / 2).toFixed(1)}" y="${(by - 6).toFixed(1)}" text-anchor="middle" font-size="13.2" font-weight="700" fill="#1e293b">${Math.round(val)}</text>`;
    });
    svg += `<text x="${cx.toFixed(1)}" y="${yBot + 22}" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">${g.lbl1}</text>`;
    svg += `<text x="${cx.toFixed(1)}" y="${yBot + 41}" text-anchor="middle" font-size="13.8" fill="#475569">${g.lbl2}</text>`;
    svg += `<text x="${cx.toFixed(1)}" y="${yBot + 61}" text-anchor="middle" font-size="13.2" font-weight="700" fill="#0369a1">E<tspan baseline-shift="sub" font-size="10">DR</tspan>: ${Math.round(g.t1E)} / ${Math.round(g.t2E)} J</text>`;
  });

  svg += `<line x1="${x0}" y1="${yTop}" x2="${x0}" y2="${yBot}" stroke="#1e293b" stroke-width="1.8"/>`;
  svg += `<line x1="${x0}" y1="${yBot}" x2="${x1}" y2="${yBot}" stroke="#1e293b" stroke-width="1.8"/>`;
  svg += `<text x="22" y="${((yTop + yBot) / 2).toFixed(1)}" text-anchor="middle" font-size="16.5" font-weight="700" fill="#0f172a" transform="rotate(-90 22 ${((yTop + yBot) / 2).toFixed(1)})">Unseen Success Rate (%, n = 100)</text>`;

  // Legend
  const lx0 = 128, ly = 398;
  series.forEach((sr, i) => {
    const lx = lx0 + i * 190;
    svg += `<rect x="${lx}" y="${ly - 13}" width="16" height="14" rx="3" fill="${sr.col}"/>`;
    svg += `<text x="${lx + 22}" y="${ly - 1}" font-size="15" font-weight="700" fill="#334155">${sr.lbl}</text>`;
  });
  svg += `<text x="${W / 2}" y="424" text-anchor="middle" font-size="13.5" fill="#64748b">Bottom annotations report Severe-DR mechanical energy E_DR (Task 1 / Task 2, Joules)</text>`;
  svg += `</svg>`;
  return svg;
}

// ============================================================================
// Panel B: L2 Regularization vs. No-L2 (lambda = 0) Full-Width Bar Comparison
// (No duplicate bottom table — clean, spacious, large >=11-12 pt equivalent fonts)
// ============================================================================
function buildAblationPanelBSvg() {
  const W = 940, H = 370;
  const q1L2 = ab1.l2QuantizationCoDesign_n100.l2_regularized;
  const q1No = ab1.l2QuantizationCoDesign_n100.no_l2_lambda0;
  const q2L2 = ab2.l2QuantizationCoDesign_n100.l2_regularized;
  const q2No = ab2.l2QuantizationCoDesign_n100.no_l2_lambda0;

  const maxWScale = 3.8;
  const maxMaeScale = 0.016;
  const yTop = 50, yBot = 282;

  let svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <rect width="${W}" height="${H}" fill="#ffffff"/>

  <!-- Left Sub-Chart: Synaptic Dynamic Range max|W| -->
  <text x="258" y="28" text-anchor="middle" font-size="17" font-weight="700" fill="#0f172a">Synaptic Dynamic Range max|W|</text>
  <line x1="82" y1="${yTop}" x2="82" y2="${yBot}" stroke="#1e293b" stroke-width="1.8"/>
  <line x1="82" y1="${yBot}" x2="438" y2="${yBot}" stroke="#1e293b" stroke-width="1.8"/>`;

  for (const val of [0, 1.0, 2.0, 3.0]) {
    const yy = mapY(val, 0, maxWScale, yBot, yTop);
    svg += `<line x1="82" y1="${yy.toFixed(1)}" x2="438" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1.2"/>`;
    svg += `<text x="72" y="${(yy + 5).toFixed(1)}" text-anchor="end" font-size="15" fill="#334155">${val.toFixed(1)}</text>`;
  }
  svg += `<text x="24" y="${((yTop + yBot) / 2).toFixed(1)}" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a" transform="rotate(-90 24 ${((yTop + yBot) / 2).toFixed(1)})">Max Weight Magnitude</text>`;

  const fmt4 = (v) => (Math.round(v * 10000 + 1e-9) / 10000).toFixed(4);
  const leftBars = [
    { x: 120, v: q1L2.maxW, col: '#0284c7', sub: `ΔW=${fmt4(q1L2.maxWeightQuantErr)}` },
    { x: 184, v: q1No.maxW, col: '#dc2626', sub: `ΔW=${fmt4(q1No.maxWeightQuantErr)}` },
    { x: 288, v: q2L2.maxW, col: '#0284c7', sub: `ΔW=${fmt4(q2L2.maxWeightQuantErr)}` },
    { x: 352, v: q2No.maxW, col: '#dc2626', sub: `ΔW=${fmt4(q2No.maxWeightQuantErr)}` }
  ];
  for (const b of leftBars) {
    const by = mapY(b.v, 0, maxWScale, yBot, yTop);
    svg += `<rect x="${b.x}" y="${by.toFixed(1)}" width="50" height="${Math.max(2, yBot - by).toFixed(1)}" rx="4" fill="${b.col}"/>`;
    svg += `<text x="${b.x + 25}" y="${(by - 20).toFixed(1)}" text-anchor="middle" font-size="15" font-weight="700" fill="${b.col}">${b.v.toFixed(2)}</text>`;
    svg += `<text x="${b.x + 25}" y="${(by - 5).toFixed(1)}" text-anchor="middle" font-size="11.8" fill="#475569">${b.sub}</text>`;
  }
  svg += `<text x="177" y="${yBot + 24}" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">Task 1 (Catching)</text>`;
  svg += `<text x="345" y="${yBot + 24}" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">Task 2 (Sorting)</text>`;

  // Right Sub-Chart: Real 500 Hz W8A32 Readout MAE
  svg += `
  <text x="724" y="28" text-anchor="middle" font-size="17" font-weight="700" fill="#0f172a">500 Hz W8A32 Closed-Loop Readout MAE</text>
  <line x1="548" y1="${yTop}" x2="548" y2="${yBot}" stroke="#1e293b" stroke-width="1.8"/>
  <line x1="548" y1="${yBot}" x2="906" y2="${yBot}" stroke="#1e293b" stroke-width="1.8"/>`;

  for (const val of [0, 0.004, 0.008, 0.012, 0.016]) {
    const yy = mapY(val, 0, maxMaeScale, yBot, yTop);
    svg += `<line x1="548" y1="${yy.toFixed(1)}" x2="906" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1.2"/>`;
    svg += `<text x="538" y="${(yy + 5).toFixed(1)}" text-anchor="end" font-size="15" fill="#334155">${val.toFixed(3)}</text>`;
  }
  svg += `<text x="480" y="${((yTop + yBot) / 2).toFixed(1)}" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a" transform="rotate(-90 480 ${((yTop + yBot) / 2).toFixed(1)})">Readout MAE (|o_W8 − o_FP32|)</text>`;

  const rightBars = [
    { x: 586, v: q1L2.readoutMae500Hz, col: '#0284c7', sub: `Max=${q1L2.readoutMaxDev.toFixed(3)}` },
    { x: 650, v: q1No.readoutMae500Hz, col: '#dc2626', sub: `Max=${q1No.readoutMaxDev.toFixed(3)}` },
    { x: 754, v: q2L2.readoutMae500Hz, col: '#0284c7', sub: `Max=${q2L2.readoutMaxDev.toFixed(3)}` },
    { x: 818, v: q2No.readoutMae500Hz, col: '#dc2626', sub: `Max=${q2No.readoutMaxDev.toFixed(3)}` }
  ];
  for (const b of rightBars) {
    const by = mapY(b.v, 0, maxMaeScale, yBot, yTop);
    svg += `<rect x="${b.x}" y="${by.toFixed(1)}" width="50" height="${Math.max(2, yBot - by).toFixed(1)}" rx="4" fill="${b.col}"/>`;
    svg += `<text x="${b.x + 25}" y="${(by - 20).toFixed(1)}" text-anchor="middle" font-size="14.5" font-weight="700" fill="${b.col}">${b.v.toFixed(4)}</text>`;
    svg += `<text x="${b.x + 25}" y="${(by - 5).toFixed(1)}" text-anchor="middle" font-size="11.8" fill="#475569">${b.sub}</text>`;
  }
  svg += `<text x="643" y="${yBot + 24}" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">Task 1 (Catching)</text>`;
  svg += `<text x="811" y="${yBot + 24}" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">Task 2 (Sorting)</text>`;

  // Clean bottom legend
  svg += `
  <rect x="148" y="334" width="18" height="14" rx="3" fill="#0284c7"/>
  <text x="172" y="346" font-size="15.5" font-weight="700" fill="#0369a1">L2-Regularized Digital DNA (λ &gt; 0 · Accuracy-Preserving W8A32)</text>
  <rect x="652" y="334" width="18" height="14" rx="3" fill="#dc2626"/>
  <text x="676" y="346" font-size="15.5" font-weight="700" fill="#b91c1c">Unregularized Ablation (λ = 0)</text>
</svg>`;
  return svg;
}

const browser = await chromium.launch({ headless: true, channel: 'msedge' });
const page = await browser.newPage({ viewport: { width: 1100, height: 600 }, deviceScaleFactor: 3 });

for (const [name, svg] of [
  ['fig_ablation_A', buildAblationPanelASvg()],
  ['fig_ablation_B', buildAblationPanelBSvg()]
]) {
  await page.setContent(`<!DOCTYPE html><html><body style="margin:0;padding:0;background:#fff;display:inline-block;">${svg}</body></html>`);
  const el = await page.$('svg');
  const outPng = path.join(OUT_DIR, `${name}.png`);
  await el.screenshot({ path: outPng });
  console.log(`[GENERATED] ${outPng}`);
}

await browser.close();
process.exit(0);
