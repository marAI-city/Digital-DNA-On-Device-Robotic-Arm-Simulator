/**
 * Generates Task 2 Publication-Quality Ablation & L2 Quantization Co-Design Figure (300+ DPI)
 * directly from verified 100-seed Round 3 ablation JSON logs:
 *   - figures/fig_ablation_A.png : n=100 Nominal vs. Severe-DR Accuracy & Energy across Ablations + Matched CTRNN
 *   - figures/fig_ablation_B.png : L2 Regularization (lambda > 0) vs. No-L2 (lambda = 0) Quantization Co-Design Audit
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
// Panel A: Dual-Task n=100 Ablations (Grouped Accuracy Bars + Energy Callouts)
// ============================================================================
function buildAblationPanelASvg() {
  const W = 620, H = 410;
  const x0 = 56, x1 = 602, yTop = 34, yBot = 298;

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

  // Grid & Y ticks
  for (const yt of [0, 20, 40, 60, 80, 100]) {
    const yy = mapY(yt, 0, 105, yBot, yTop);
    svg += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x1}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${x0 - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#334155">${yt}%</text>`;
  }

  // Highlight Full DNA group
  const gw = (x1 - x0) / groups.length;
  svg += `<rect x="${x0 + 3}" y="${yTop}" width="${(gw - 6).toFixed(1)}" height="${yBot - yTop}" fill="#e0f2fe" opacity="0.45"/>`;

  const barW = 16;
  const gap = 3;
  const series = [
    { key: 't1Nom', col: '#0284c7', lbl: 'T1 Nom' },
    { key: 't1Dr',  col: '#38bdf8', lbl: 'T1 SevDR' },
    { key: 't2Nom', col: '#0f766e', lbl: 'T2 Nom' },
    { key: 't2Dr',  col: '#34d399', lbl: 'T2 SevDR' }
  ];

  groups.forEach((g, gi) => {
    const cx = x0 + (gi + 0.5) * gw;
    const totalW = series.length * barW + (series.length - 1) * gap;
    const bx0 = cx - totalW / 2;
    series.forEach((sr, si) => {
      const val = g[sr.key];
      const bx = bx0 + si * (barW + gap);
      const by = mapY(val, 0, 105, yBot, yTop);
      const bh = Math.max(1.5, yBot - by);
      svg += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW}" height="${bh.toFixed(1)}" rx="2" fill="${sr.col}"/>`;
      svg += `<text x="${(bx + barW / 2).toFixed(1)}" y="${(by - 4).toFixed(1)}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#1e293b">${Math.round(val)}</text>`;
    });
    svg += `<text x="${cx.toFixed(1)}" y="${yBot + 16}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0f172a">${g.lbl1}</text>`;
    svg += `<text x="${cx.toFixed(1)}" y="${yBot + 29}" text-anchor="middle" font-size="9.0" fill="#475569">${g.lbl2}</text>`;
    svg += `<text x="${cx.toFixed(1)}" y="${yBot + 42}" text-anchor="middle" font-size="8.4" fill="#0369a1">E<tspan baseline-shift="sub" font-size="6.8">DR</tspan>: ${Math.round(g.t1E)}/${Math.round(g.t2E)} J</text>`;
  });

  // Axes
  svg += `<line x1="${x0}" y1="${yTop}" x2="${x0}" y2="${yBot}" stroke="#334155" stroke-width="1.4"/>`;
  svg += `<line x1="${x0}" y1="${yBot}" x2="${x1}" y2="${yBot}" stroke="#334155" stroke-width="1.4"/>`;
  svg += `<text x="16" y="${((yTop + yBot) / 2).toFixed(1)}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a" transform="rotate(-90 16 ${((yTop + yBot) / 2).toFixed(1)})">Unseen Success Rate (%, n = 100)</text>`;

  // Legend
  const lx0 = 98, ly = 376;
  series.forEach((sr, i) => {
    const lx = lx0 + i * 120;
    svg += `<rect x="${lx}" y="${ly - 9}" width="12" height="10" rx="2" fill="${sr.col}"/>`;
    svg += `<text x="${lx + 17}" y="${ly}" font-size="10.2" font-weight="700" fill="#334155">${sr.lbl}</text>`;
  });
  svg += `<text x="${W / 2}" y="398" text-anchor="middle" font-size="9.4" fill="#64748b">Bottom annotations show Severe-DR mechanical energy E_DR (Task 1 / Task 2, in Joules)</text>`;
  svg += `</svg>`;
  return svg;
}

// ============================================================================
// Panel B: L2 Regularization vs. Unregularized (lambda = 0) Quantization Audit
// ============================================================================
function buildAblationPanelBSvg() {
  const W = 620, H = 410;
  const q1L2 = ab1.l2QuantizationCoDesign_n100.l2_regularized;
  const q1No = ab1.l2QuantizationCoDesign_n100.no_l2_lambda0;
  const q2L2 = ab2.l2QuantizationCoDesign_n100.l2_regularized;
  const q2No = ab2.l2QuantizationCoDesign_n100.no_l2_lambda0;

  // Left half: Weight Dynamic Range max|W| & Quantization Error max|dW| (log/linear clean paired bars)
  // Right half: 500 Hz Readout MAE & W8A32 Closed-Loop Unseen Accuracy Retention (n=100)
  const maxWScale = 4.0;
  const maxMaeScale = 0.016;

  let svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <rect width="${W}" height="${H}" fill="#ffffff"/>

  <!-- Left Sub-Chart: Weight Dynamic Range max|W| -->
  <text x="160" y="22" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Synaptic Dynamic Range max|W|</text>
  <line x1="56" y1="36" x2="56" y2="210" stroke="#334155" stroke-width="1.3"/>
  <line x1="56" y1="210" x2="290" y2="210" stroke="#334155" stroke-width="1.3"/>`;

  for (let i = 0; i <= 4; i++) {
    const val = (maxWScale * i) / 4;
    const yy = mapY(val, 0, maxWScale, 210, 38);
    svg += `<line x1="56" y1="${yy.toFixed(1)}" x2="290" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="50" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" font-size="9.8" fill="#475569">${val.toFixed(1)}</text>`;
  }

  const leftBars = [
    { x: 86,  v: q1L2.maxW, col: '#0284c7', sub: `ΔW=${q1L2.maxWeightQuantErr.toFixed(4)}`, grp: 'Task 1' },
    { x: 128, v: q1No.maxW, col: '#dc2626', sub: `ΔW=${q1No.maxWeightQuantErr.toFixed(4)}`, grp: '' },
    { x: 196, v: q2L2.maxW, col: '#0284c7', sub: `ΔW=${q2L2.maxWeightQuantErr.toFixed(4)}`, grp: 'Task 2' },
    { x: 238, v: q2No.maxW, col: '#dc2626', sub: `ΔW=${q2No.maxWeightQuantErr.toFixed(4)}`, grp: '' }
  ];
  for (const b of leftBars) {
    const by = mapY(b.v, 0, maxWScale, 210, 38);
    svg += `<rect x="${b.x}" y="${by.toFixed(1)}" width="32" height="${Math.max(2, 210 - by).toFixed(1)}" rx="3" fill="${b.col}"/>`;
    svg += `<text x="${b.x + 16}" y="${(by - 4).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="${b.col}">${b.v.toFixed(2)}</text>`;
  }
  svg += `<text x="123" y="226" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">Task 1 (Catch)</text>`;
  svg += `<text x="233" y="226" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">Task 2 (Sort)</text>`;

  // Right Sub-Chart: Real 500 Hz W8A32 Readout MAE
  svg += `
  <text x="468" y="22" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">500 Hz W8A32 Readout MAE</text>
  <line x1="362" y1="36" x2="362" y2="210" stroke="#334155" stroke-width="1.3"/>
  <line x1="362" y1="210" x2="598" y2="210" stroke="#334155" stroke-width="1.3"/>`;

  for (let i = 0; i <= 4; i++) {
    const val = (maxMaeScale * i) / 4;
    const yy = mapY(val, 0, maxMaeScale, 210, 38);
    svg += `<line x1="362" y1="${yy.toFixed(1)}" x2="598" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="356" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" font-size="9.8" fill="#475569">${val.toFixed(3)}</text>`;
  }

  const rightBars = [
    { x: 392, v: q1L2.readoutMae500Hz, col: '#0284c7' },
    { x: 434, v: q1No.readoutMae500Hz, col: '#dc2626' },
    { x: 502, v: q2L2.readoutMae500Hz, col: '#0284c7' },
    { x: 544, v: q2No.readoutMae500Hz, col: '#dc2626' }
  ];
  for (const b of rightBars) {
    const by = mapY(b.v, 0, maxMaeScale, 210, 38);
    svg += `<rect x="${b.x}" y="${by.toFixed(1)}" width="32" height="${Math.max(2, 210 - by).toFixed(1)}" rx="3" fill="${b.col}"/>`;
    svg += `<text x="${b.x + 16}" y="${(by - 4).toFixed(1)}" text-anchor="middle" font-size="9.3" font-weight="700" fill="${b.col}">${b.v.toFixed(4)}</text>`;
  }
  svg += `<text x="429" y="226" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">Task 1 (Catch)</text>`;
  svg += `<text x="539" y="226" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">Task 2 (Sort)</text>`;

  // Bottom Summary Comparison Table Card (FP32 -> W8A32 n=100 Accuracy & Weight Error)
  svg += `
  <rect x="24" y="246" width="574" height="122" rx="7" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3"/>
  <text x="311" y="264" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">Closed-Loop FP32 → 912 B W8A32 Post-Training Quantization Audit (n = 100 Unseen Seeds)</text>
  <line x1="36" y1="272" x2="586" y2="272" stroke="#cbd5e1" stroke-width="1"/>
  <text x="44" y="288" font-size="9.5" font-weight="700" fill="#334155">Training Variant</text>
  <text x="196" y="288" text-anchor="middle" font-size="9.5" font-weight="700" fill="#334155">max|Ŵ−W|</text>
  <text x="306" y="288" text-anchor="middle" font-size="9.5" font-weight="700" fill="#334155">T1 FP32→W8 (Nom/DR)</text>
  <text x="438" y="288" text-anchor="middle" font-size="9.5" font-weight="700" fill="#334155">T2 FP32→W8 (Nom/DR)</text>
  <text x="548" y="288" text-anchor="middle" font-size="9.5" font-weight="700" fill="#334155">Max |Δo|</text>

  <rect x="36" y="295" width="550" height="30" rx="4" fill="#e0f2fe"/>
  <text x="44" y="314" font-size="9.5" font-weight="700" fill="#0369a1">L2-Regularized (λ &gt; 0)</text>
  <text x="196" y="314" text-anchor="middle" font-size="9.3" font-weight="700" fill="#0369a1">${q1L2.maxWeightQuantErr.toFixed(4)} / ${q2L2.maxWeightQuantErr.toFixed(4)}</text>
  <text x="306" y="314" text-anchor="middle" font-size="9.2" fill="#0f172a">${q1L2.fp32.nomPct}→${q1L2.w8a32.nomPct}% · ${q1L2.fp32.drPct}→${q1L2.w8a32.drPct}%</text>
  <text x="438" y="314" text-anchor="middle" font-size="9.2" fill="#0f172a">${q2L2.fp32.nomPct}→${q2L2.w8a32.nomPct}% · ${q2L2.fp32.drPct}→${q2L2.w8a32.drPct}%</text>
  <text x="548" y="314" text-anchor="middle" font-size="9.2" font-weight="700" fill="#047857">${q1L2.readoutMaxDev.toFixed(3)} / ${q2L2.readoutMaxDev.toFixed(3)}</text>

  <rect x="36" y="331" width="550" height="30" rx="4" fill="#fef2f2"/>
  <text x="44" y="350" font-size="9.5" font-weight="700" fill="#b91c1c">Unregularized (λ = 0)</text>
  <text x="196" y="350" text-anchor="middle" font-size="9.3" font-weight="700" fill="#b91c1c">${q1No.maxWeightQuantErr.toFixed(4)} / ${q2No.maxWeightQuantErr.toFixed(4)}</text>
  <text x="306" y="350" text-anchor="middle" font-size="9.2" fill="#0f172a">${q1No.fp32.nomPct}→${q1No.w8a32.nomPct}% · ${q1No.fp32.drPct}→${q1No.w8a32.drPct}%</text>
  <text x="438" y="350" text-anchor="middle" font-size="9.2" fill="#0f172a">${q2No.fp32.nomPct}→${q2No.w8a32.nomPct}% · ${q2No.fp32.drPct}→${q2No.w8a32.drPct}%</text>
  <text x="548" y="350" text-anchor="middle" font-size="9.2" font-weight="700" fill="#b91c1c">${q1No.readoutMaxDev.toFixed(3)} / ${q2No.readoutMaxDev.toFixed(3)}</text>

  <!-- Legend -->
  <rect x="130" y="383" width="12" height="10" rx="2" fill="#0284c7"/>
  <text x="147" y="392" font-size="10.2" font-weight="700" fill="#0369a1">L2-Regularized Digital DNA (λ &gt; 0)</text>
  <rect x="358" y="383" width="12" height="10" rx="2" fill="#dc2626"/>
  <text x="375" y="392" font-size="10.2" font-weight="700" fill="#b91c1c">Unregularized Ablation (λ = 0)</text>
</svg>`;
  return svg;
}

const browser = await chromium.launch({ headless: true, channel: 'msedge' });
const page = await browser.newPage({ viewport: { width: 800, height: 600 }, deviceScaleFactor: 4 });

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
