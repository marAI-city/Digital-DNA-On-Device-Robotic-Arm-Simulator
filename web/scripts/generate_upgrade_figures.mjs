/**
 * Generates JCDE V3.1-compliant high-DPI (300+ DPI), full-width vertically stacked
 * vector-rasterized PNG figures for:
 *   - Figure 9 (fig_7_A.png, fig_7_B.png): Accuracy-Memory-Latency Pareto Frontier (920x420 -> 2760x1260 px)
 *   - Figure 10 (fig_8_A.png, fig_8_B.png): Ceiling-Breaking Difficulty Scaling (920x415 -> 2760x1245 px)
 * Print-equivalent fonts >=11-12 pt when placed at 0.90-0.92\textwidth in JCDE single-column A4.
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const ROOT = path.resolve(process.cwd(), '..');
const PARETO_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'heavy_pareto');
const R3_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'round3_final');
const OUT_DIR = path.join(ROOT, 'overleaf_jcde_submission', 'figures');
fs.mkdirSync(OUT_DIR, { recursive: true });

const part1 = JSON.parse(fs.readFileSync(path.join(PARETO_DIR, 'pareto_and_single_shot.json'), 'utf-8'));
const part2 = JSON.parse(fs.readFileSync(path.join(PARETO_DIR, 'binC_declutter_part2.json'), 'utf-8'));
const d3 = JSON.parse(fs.readFileSync(path.join(R3_DIR, 'round3_diagnostics.json'), 'utf-8'));

// Sync Task 2 Nominal MLP-256 to single-source verified value from current codebase (74%)
const mlpT2NomVerified = d3.realisticPhysicsSensitivity_n100[0].task2.mlp256.pct;

const pT1 = part1.paretoFrontier_n100.baseball;
const pT2 = {
  ...part1.paretoFrontier_n100.bin_sorting,
  mlp256: { ...part1.paretoFrontier_n100.bin_sorting.mlp256, nomPct: mlpT2NomVerified }
};
const t1Scale = part1.task1DynamicScaling_n100;
const ssClut = part1.task2ClutterSingleShot_n100;
const dcClut = part2.task2ClutterBinCDeclutter_n50 || part2.task2ClutterBinCDeclutter_n60;

const mapLogX = (kb, minLog, maxLog, x0, x1) => x0 + ((Math.log10(kb) - minLog) / (maxLog - minLog)) * (x1 - x0);
const mapY = (val, minV, maxV, yBot, yTop) => yBot - ((val - minV) / (maxV - minV)) * (yBot - yTop);

// ============================================================================
// Figure 9A & 9B: Accuracy-Memory-Latency Pareto Frontier (Full-Width 920 x 420)
// ============================================================================
function buildParetoSvg(taskKey, data, isTask2) {
  const W = 920, H = 425;
  const x0 = 84, x1 = 892, yTop = 34, yBot = 326;
  const minLog = -0.35, maxLog = 4.65; // ~0.45 KB to ~45 MB
  const minY = isTask2 ? 0 : 60, maxY = 105;

  // Collision-free wide-canvas callout positions with generous spacing
  const points = isTask2 ? [
    { key: 'dna', label: 'Digital DNA (912 B)', kb: 0.891, nom: data.dna.nomPct, dr: data.dna.drPct, col: '#0284c7', r: 9.5, lx: 186, ly: 130, align: 'start' },
    { key: 'mlp256', label: 'MLP-256 (284 KB)', kb: 284.03, nom: data.mlp256.nomPct, dr: data.mlp256.drPct, col: '#64748b', r: 7.5, lx: 430, ly: 174, align: 'end' },
    { key: 'lstm128', label: 'LSTM-128 (300 KB)', kb: 300.03, nom: data.lstm128.nomPct, dr: data.lstm128.drPct, col: '#7c3aed', r: 7.5, lx: 452, ly: 62, align: 'end' },
    { key: 'diff_0ms', label: 'Diffusion 1.74M (0 ms)', kb: 6803.03, nom: data.diff_0ms.nomPct, dr: data.diff_0ms.drPct, col: '#d97706', r: 7.5, hollow: true, lx: 678, ly: 58, align: 'end' },
    { key: 'diff_real', label: 'Diffusion (14 ms CPU)', kb: 6803.03, nom: data.diff_real.nomPct, dr: data.diff_real.drPct, col: '#dc2626', r: 8.0, lx: 716, ly: 182, align: 'end' },
    { key: 'act_0ms', label: 'ACT 3.12M (0 ms)', kb: 12206.28, nom: data.act_0ms.nomPct, dr: data.act_0ms.drPct, col: '#0f766e', r: 7.5, hollow: true, lx: 884, ly: 52, align: 'end', side: 'left' },
    { key: 'act_real', label: 'ACT (4 ms CPU)', kb: 12206.28, nom: data.act_real.nomPct, dr: data.act_real.drPct, col: '#047857', r: 7.5, lx: 884, ly: 224, align: 'end', side: 'left' }
  ] : [
    { key: 'dna', label: 'Digital DNA (912 B)', kb: 0.891, nom: data.dna.nomPct, dr: data.dna.drPct, col: '#0284c7', r: 9.5, lx: 186, ly: 126, align: 'start' },
    { key: 'mlp256', label: 'MLP-256 (284 KB)', kb: 284.03, nom: data.mlp256.nomPct, dr: data.mlp256.drPct, col: '#64748b', r: 7.5, lx: 432, ly: 184, align: 'end' },
    { key: 'lstm128', label: 'LSTM-128 (300 KB)', kb: 300.03, nom: data.lstm128.nomPct, dr: data.lstm128.drPct, col: '#7c3aed', r: 7.5, lx: 472, ly: 58, align: 'end' },
    { key: 'diff_0ms', label: 'Diffusion 1.74M (0 ms)', kb: 6803.03, nom: data.diff_0ms.nomPct, dr: data.diff_0ms.drPct, col: '#d97706', r: 7.5, hollow: true, lx: 684, ly: 58, align: 'end' },
    { key: 'diff_real', label: 'Diffusion (14 ms CPU)', kb: 6803.03, nom: data.diff_real.nomPct, dr: data.diff_real.drPct, col: '#dc2626', r: 8.0, lx: 710, ly: 242, align: 'end' },
    { key: 'act_0ms', label: 'ACT 3.12M (0 ms)', kb: 12206.28, nom: data.act_0ms.nomPct, dr: data.act_0ms.drPct, col: '#0f766e', r: 7.5, hollow: true, lx: 884, ly: 58, align: 'end', side: 'left' },
    { key: 'act_real', label: 'ACT (4 ms CPU)', kb: 12206.28, nom: data.act_real.nomPct, dr: data.act_real.drPct, col: '#047857', r: 7.5, lx: 884, ly: 188, align: 'end', side: 'left' }
  ];

  const yTicks = isTask2 ? [0, 20, 40, 60, 80, 100] : [60, 70, 80, 90, 100];
  const xTicks = [
    { kb: 1, lbl: '1 KB' }, { kb: 10, lbl: '10 KB' }, { kb: 100, lbl: '100 KB' },
    { kb: 1000, lbl: '1 MB' }, { kb: 10000, lbl: '10 MB' }
  ];

  let svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <rect width="${W}" height="${H}" fill="#ffffff"/>
  <!-- Sub-1 KB MCU Zone -->
  <rect x="${x0}" y="${yTop}" width="${(mapLogX(1.0, minLog, maxLog, x0, x1) - x0).toFixed(1)}" height="${yBot - yTop}" fill="#e0f2fe" opacity="0.62"/>
  <text x="${(x0 + 8).toFixed(1)}" y="${yBot - 12}" text-anchor="start" font-size="14" font-weight="700" fill="#0369a1">&lt; 1 KB MCU</text>`;

  for (const yt of yTicks) {
    const yy = mapY(yt, minY, maxY, yBot, yTop);
    svg += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x1}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1.2"/>`;
    svg += `<text x="${x0 - 10}" y="${(yy + 5).toFixed(1)}" text-anchor="end" font-size="15.5" fill="#334155">${yt}%</text>`;
  }
  for (const xt of xTicks) {
    const xx = mapLogX(xt.kb, minLog, maxLog, x0, x1);
    svg += `<line x1="${xx.toFixed(1)}" y1="${yTop}" x2="${xx.toFixed(1)}" y2="${yBot}" stroke="#e2e8f0" stroke-width="1.2" stroke-dasharray="4,4"/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${yBot + 24}" text-anchor="middle" font-size="15.5" fill="#334155">${xt.lbl}</text>`;
  }

  svg += `<line x1="${x0}" y1="${yBot}" x2="${x1}" y2="${yBot}" stroke="#1e293b" stroke-width="1.8"/>
  <line x1="${x0}" y1="${yTop}" x2="${x0}" y2="${yBot}" stroke="#1e293b" stroke-width="1.8"/>`;

  // Latency drop indicator for Diffusion
  const d0x = mapLogX(6803.03, minLog, maxLog, x0, x1);
  const d0y = mapY(data.diff_0ms.nomPct, minY, maxY, yBot, yTop);
  const dRy = mapY(data.diff_real.nomPct, minY, maxY, yBot, yTop);
  if (Math.abs(dRy - d0y) > 4) {
    svg += `<line x1="${d0x.toFixed(1)}" y1="${(d0y + 8).toFixed(1)}" x2="${d0x.toFixed(1)}" y2="${(dRy - 9).toFixed(1)}" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="4,3"/>`;
  }

  // Reference parity line from Digital DNA
  const dnaX = mapLogX(0.891, minLog, maxLog, x0, x1);
  const dnaY = mapY(data.dna.nomPct, minY, maxY, yBot, yTop);
  svg += `<line x1="${dnaX.toFixed(1)}" y1="${dnaY.toFixed(1)}" x2="${x1 - 14}" y2="${dnaY.toFixed(1)}" stroke="#0284c7" stroke-width="1.6" stroke-dasharray="6,5" opacity="0.65"/>`;

  // Classical FSM reference line for Task 2
  if (isTask2 && data.fsm) {
    const fsmY = mapY(data.fsm.nomPct, minY, maxY, yBot, yTop);
    svg += `<line x1="${x0}" y1="${fsmY.toFixed(1)}" x2="${x1}" y2="${fsmY.toFixed(1)}" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="7,5"/>`;
    svg += `<text x="${x1 - 10}" y="${(fsmY - 9).toFixed(1)}" text-anchor="end" font-size="14.5" font-weight="700" fill="#64748b">Classical Analytical FSM (0p): ${data.fsm.nomPct}% Nom / ${data.fsm.drPct}% SevDR</text>`;
  }

  for (const pt of points) {
    const px = mapLogX(pt.kb, minLog, maxLog, x0, x1);
    const pyNom = mapY(pt.nom, minY, maxY, yBot, yTop);
    const pyDr = mapY(pt.dr, minY, maxY, yBot, yTop);
    svg += `<line x1="${px.toFixed(1)}" y1="${pyNom.toFixed(1)}" x2="${px.toFixed(1)}" y2="${pyDr.toFixed(1)}" stroke="${pt.col}" stroke-width="1.6" opacity="0.5"/>`;
    svg += `<rect x="${(px - 5.2).toFixed(1)}" y="${(pyDr - 5.2).toFixed(1)}" width="10.4" height="10.4" fill="${pt.hollow ? '#ffffff' : pt.col}" stroke="${pt.col}" stroke-width="2.1" transform="rotate(45 ${px.toFixed(1)} ${pyDr.toFixed(1)})"/>`;
    svg += `<circle cx="${px.toFixed(1)}" cy="${pyNom.toFixed(1)}" r="${pt.r}" fill="${pt.hollow ? '#ffffff' : pt.col}" stroke="${pt.col}" stroke-width="2.5"/>`;
    const lEndX = pt.side === 'left' ? pt.lx - 66 : (pt.align === 'end' ? pt.lx + 5 : pt.lx - 5);
    const lEndY = pt.side === 'left' ? (pt.ly > pyNom ? pt.ly - 14 : pt.ly + 21) : pt.ly + 2;
    svg += `<line x1="${px.toFixed(1)}" y1="${pyNom.toFixed(1)}" x2="${lEndX.toFixed(1)}" y2="${lEndY.toFixed(1)}" stroke="${pt.col}" stroke-width="1.1" opacity="0.55"/>`;
    svg += `<text x="${pt.lx.toFixed(1)}" y="${pt.ly.toFixed(1)}" text-anchor="${pt.align}" font-size="14.5" font-weight="700" fill="${pt.col}">${pt.label}</text>`;
    svg += `<text x="${pt.lx.toFixed(1)}" y="${(pt.ly + 17.5).toFixed(1)}" text-anchor="${pt.align}" font-size="13.8" font-weight="700" fill="#334155">${pt.nom}% / ${pt.dr}%</text>`;
  }

  svg += `
  <text x="${(x0 + x1) / 2}" y="${H - 48}" text-anchor="middle" font-size="16.5" font-weight="700" fill="#0f172a">Model Parameter Storage Footprint (log scale, KB / MB)</text>
  <text x="24" y="${(yTop + yBot) / 2}" text-anchor="middle" font-size="16.5" font-weight="700" fill="#0f172a" transform="rotate(-90 24 ${(yTop + yBot) / 2})">Unseen Success Rate (%, n = 100)</text>
  <circle cx="152" cy="${H - 18}" r="6" fill="#1e293b"/>
  <text x="166" y="${H - 13}" font-size="14.8" fill="#1e293b">Nominal (filled = real CPU; hollow = 0 ms ideal)</text>
  <rect x="572" y="${H - 24}" width="10.5" height="10.5" fill="#1e293b" transform="rotate(45 577 ${H - 18})"/>
  <text x="592" y="${H - 13}" font-size="14.8" fill="#1e293b">Severe DR (all-geom)</text>
</svg>`;
  return svg;
}

// ============================================================================
// Figure 10A: Task 1 5-Tier Dynamic Stress Scaling (Full-Width 920 x 415)
// ============================================================================
function buildTask1ScalingSvg() {
  const W = 920, H = 418;
  const x0 = 84, x1 = 890, yTop = 28, yBot = 290;
  const series = [
    { key: 'dna', name: 'Digital DNA (912 B, 0.58 µs)', col: '#0284c7', dash: '', w: 3.4 },
    { key: 'lstm128', name: 'LSTM-128 (300 KB)', col: '#7c3aed', dash: '8,4', w: 2.3 },
    { key: 'mlp256', name: 'MLP-256 (284 KB)', col: '#64748b', dash: '4,4', w: 2.2 },
    { key: 'act_real', name: 'ACT 3.12M (4 ms CPU)', col: '#047857', dash: '', w: 2.3 },
    { key: 'diff_0ms', name: 'Diffusion 1.74M (0 ms ideal)', col: '#d97706', dash: '7,4', w: 2.2 },
    { key: 'diff_real', name: 'Diffusion 1.74M (14 ms CPU)', col: '#dc2626', dash: '', w: 2.8 }
  ];
  const tierLabels = ['T1\n1.7–2.3', 'T2\n2.3–3.0', 'T3\n3.0–3.6', 'T4\n3.6–4.2', 'T5\n4.2–4.8'];
  const mapX = (i) => x0 + 48 + (i / 4) * (x1 - x0 - 96);

  let svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <rect width="${W}" height="${H}" fill="#ffffff"/>`;

  for (const yt of [0, 20, 40, 60, 80, 100]) {
    const yy = mapY(yt, 0, 108, yBot, yTop);
    svg += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x1}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1.2"/>`;
    svg += `<text x="${x0 - 10}" y="${(yy + 5).toFixed(1)}" text-anchor="end" font-size="15.5" fill="#334155">${yt}%</text>`;
  }
  for (let i = 0; i < 5; i++) {
    const xx = mapX(i);
    const [l1, l2] = tierLabels[i].split('\n');
    svg += `<line x1="${xx.toFixed(1)}" y1="${yTop}" x2="${xx.toFixed(1)}" y2="${yBot}" stroke="#f1f5f9" stroke-width="1.2"/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${yBot + 22}" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">${l1}</text>`;
    svg += `<text x="${xx.toFixed(1)}" y="${yBot + 41}" text-anchor="middle" font-size="14" fill="#475569">${l2} m/s</text>`;
  }
  svg += `<line x1="${x0}" y1="${yBot}" x2="${x1}" y2="${yBot}" stroke="#1e293b" stroke-width="1.8"/>
  <line x1="${x0}" y1="${yTop}" x2="${x0}" y2="${yBot}" stroke="#1e293b" stroke-width="1.8"/>`;

  const upper = t1Scale.map((r, i) => `${mapX(i).toFixed(1)},${mapY(r.dna.ci[1], 0, 108, yBot, yTop).toFixed(1)}`).join(' ');
  const lower = [...t1Scale].reverse().map((r, ri) => `${mapX(4 - ri).toFixed(1)},${mapY(r.dna.ci[0], 0, 108, yBot, yTop).toFixed(1)}`).join(' ');
  svg += `<polygon points="${upper} ${lower}" fill="#0284c7" opacity="0.14"/>`;

  for (const s of series) {
    const pts = t1Scale.map((r, i) => `${mapX(i).toFixed(1)},${mapY(r[s.key].pct, 0, 108, yBot, yTop).toFixed(1)}`).join(' ');
    svg += `<polyline fill="none" stroke="${s.col}" stroke-width="${s.w}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} points="${pts}"/>`;
    for (let i = 0; i < 5; i++) {
      const cx = mapX(i), cy = mapY(t1Scale[i][s.key].pct, 0, 108, yBot, yTop);
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${s.key === 'dna' ? 5.5 : 4.3}" fill="${s.col}" stroke="#ffffff" stroke-width="1.2"/>`;
    }
  }

  for (const idx of [0, 2, 4]) {
    const cx = mapX(idx);
    const dnaV = t1Scale[idx].dna.pct;
    const diffV = t1Scale[idx].diff_real.pct;
    const topV = Math.max(dnaV, t1Scale[idx].lstm128.pct, t1Scale[idx].mlp256.pct);
    svg += `<text x="${cx.toFixed(1)}" y="${(mapY(topV, 0, 108, yBot, yTop) - 12).toFixed(1)}" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0284c7">DNA ${dnaV}%</text>`;
    svg += `<text x="${cx.toFixed(1)}" y="${(mapY(diffV, 0, 108, yBot, yTop) + 22).toFixed(1)}" text-anchor="middle" font-size="14.5" font-weight="700" fill="#dc2626">Diff ${diffV}%</text>`;
  }

  svg += `<text x="${(x0 + x1) / 2}" y="${yBot + 66}" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">Progressive Dynamic Stress Tier (Speed, Spin, &amp; Visual Noise)</text>
  <text x="24" y="${(yTop + yBot) / 2}" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a" transform="rotate(-90 24 ${(yTop + yBot) / 2})">Unseen Catch Success (%, n = 100 / tier)</text>`;

  // 2-row x 3-col bottom legend with large readable print text
  series.forEach((s, idx) => {
    const col = idx % 3, row = Math.floor(idx / 3);
    const lx = 54 + col * 288, ly = H - 36 + row * 22;
    svg += `<line x1="${lx}" y1="${ly}" x2="${lx + 24}" y2="${ly}" stroke="${s.col}" stroke-width="${s.w}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    svg += `<text x="${lx + 32}" y="${ly + 5}" font-size="14.2" fill="#1e293b">${s.name}</text>`;
  });
  svg += `</svg>`;
  return svg;
}

// ============================================================================
// Figure 10B: Task 2 High-Density Clutter Scaling (Full-Width 920 x 418)
// ============================================================================
function buildTask2ClutterSvg() {
  const W = 920, H = 418;
  const x0 = 84, x1 = 890, yTop = 28, yBot = 290;
  const ks = [2, 4, 6, 8, 10];
  const mapX = (i) => x0 + 48 + (i / 4) * (x1 - x0 - 96);

  const lines = [
    { name: 'DNA 1-Gene Singul. (912 B)', vals: dcClut.map(r => r.dna_1gene_912B.pct), ci: dcClut.map(r => r.dna_1gene_912B.ci), col: '#0369a1', dash: '', w: 3.3, fillBand: true },
    { name: 'DNA 2-Gene Bin-C (1.8 KB)', vals: dcClut.map(r => r.dna_2gene_1824B.pct), col: '#0ea5e9', dash: '8,4', w: 2.7 },
    { name: 'LSTM-128 2-Sk. Bin-C (600 KB)', vals: dcClut.map(r => r.lstm128_2skill.pct), col: '#7c3aed', dash: '4,4', w: 2.3 },
    { name: 'ACT 1-Sk. Singul. (12.2 MB)', vals: dcClut.map(r => r.act_1skill.pct), col: '#047857', dash: '7,4', w: 2.2 },
    { name: 'DNA Single-Shot (912 B)', vals: ssClut.map(r => r.dna.pct), col: '#dc2626', dash: '', w: 2.6 },
    { name: 'Classical FSM Single-Shot', vals: ssClut.map(r => r.fsm.pct), col: '#94a3b8', dash: '3,4', w: 2.1 }
  ];

  let svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <rect width="${W}" height="${H}" fill="#ffffff"/>`;

  for (const yt of [0, 20, 40, 60, 80, 100]) {
    const yy = mapY(yt, 0, 108, yBot, yTop);
    svg += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x1}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1.2"/>`;
    svg += `<text x="${x0 - 10}" y="${(yy + 5).toFixed(1)}" text-anchor="end" font-size="15.5" fill="#334155">${yt}%</text>`;
  }
  for (let i = 0; i < 5; i++) {
    const xx = mapX(i);
    svg += `<line x1="${xx.toFixed(1)}" y1="${yTop}" x2="${xx.toFixed(1)}" y2="${yBot}" stroke="#f1f5f9" stroke-width="1.2"/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${yBot + 22}" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">K = ${ks[i]}</text>`;
    svg += `<text x="${xx.toFixed(1)}" y="${yBot + 41}" text-anchor="middle" font-size="14" fill="#475569">(${ks[i] + 1} balls)</text>`;
  }
  svg += `<line x1="${x0}" y1="${yBot}" x2="${x1}" y2="${yBot}" stroke="#1e293b" stroke-width="1.8"/>
  <line x1="${x0}" y1="${yTop}" x2="${x0}" y2="${yBot}" stroke="#1e293b" stroke-width="1.8"/>`;

  const bLine = lines[0];
  const up = bLine.ci.map((c, i) => `${mapX(i).toFixed(1)},${mapY(c[1], 0, 108, yBot, yTop).toFixed(1)}`).join(' ');
  const lo = [...bLine.ci].reverse().map((c, ri) => `${mapX(4 - ri).toFixed(1)},${mapY(c[0], 0, 108, yBot, yTop).toFixed(1)}`).join(' ');
  svg += `<polygon points="${up} ${lo}" fill="#0284c7" opacity="0.14"/>`;

  for (const ln of lines) {
    const pts = ln.vals.map((v, i) => `${mapX(i).toFixed(1)},${mapY(v, 0, 108, yBot, yTop).toFixed(1)}`).join(' ');
    svg += `<polyline fill="none" stroke="${ln.col}" stroke-width="${ln.w}" ${ln.dash ? `stroke-dasharray="${ln.dash}"` : ''} points="${pts}"/>`;
    for (let i = 0; i < 5; i++) {
      const cx = mapX(i), cy = mapY(ln.vals[i], 0, 108, yBot, yTop);
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${ln.fillBand ? 5.5 : 4.3}" fill="${ln.col}" stroke="#ffffff" stroke-width="1.2"/>`;
    }
  }

  for (const idx of [1, 2, 3, 4]) {
    const cx = mapX(idx);
    const vBest = Math.max(lines[0].vals[idx], lines[1].vals[idx]);
    const vSs = lines[4].vals[idx];
    svg += `<text x="${cx.toFixed(1)}" y="${(mapY(vBest, 0, 108, yBot, yTop) - 12).toFixed(1)}" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0369a1">${vBest}%</text>`;
    const ssDy = idx >= 2 ? -12 : 21;
    svg += `<text x="${cx.toFixed(1)}" y="${(mapY(vSs, 0, 108, yBot, yTop) + ssDy).toFixed(1)}" text-anchor="middle" font-size="14.5" font-weight="700" fill="#dc2626">${vSs}%</text>`;
  }

  svg += `<text x="${(x0 + x1) / 2}" y="${yBot + 66}" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">Red Distractor Density inside 30 × 30 cm Source Bin A (K)</text>
  <text x="24" y="${(yTop + yBot) / 2}" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a" transform="rotate(-90 24 ${(yTop + yBot) / 2})">Blue Target Sorting Success (%)</text>`;

  lines.forEach((s, idx) => {
    const col = idx % 3, row = Math.floor(idx / 3);
    const lx = 40 + col * 294, ly = H - 36 + row * 22;
    svg += `<line x1="${lx}" y1="${ly}" x2="${lx + 24}" y2="${ly}" stroke="${s.col}" stroke-width="${s.w}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    svg += `<text x="${lx + 32}" y="${ly + 5}" font-size="14" fill="#1e293b">${s.name}</text>`;
  });
  svg += `</svg>`;
  return svg;
}

const targets = [
  { name: 'fig_7_A.png', svg: buildParetoSvg('baseball', pT1, false), w: 920, h: 425 },
  { name: 'fig_7_B.png', svg: buildParetoSvg('bin_sorting', pT2, true), w: 920, h: 425 },
  { name: 'fig_8_A.png', svg: buildTask1ScalingSvg(), w: 920, h: 418 },
  { name: 'fig_8_B.png', svg: buildTask2ClutterSvg(), w: 920, h: 418 }
];

let browser;
try {
  try { browser = await chromium.launch({ channel: 'msedge', headless: true }); }
  catch { browser = await chromium.launch({ channel: 'chrome', headless: true }); }
  const ctx = await browser.newContext({ viewport: { width: 1100, height: 600 }, deviceScaleFactor: 3 });
  const page = await ctx.newPage();
  for (const t of targets) {
    await page.setViewportSize({ width: t.w, height: t.h });
    await page.setContent(`<!doctype html><html><body style="margin:0;padding:0;background:#fff;">${t.svg}</body></html>`);
    await page.screenshot({ path: path.join(OUT_DIR, t.name) });
    console.log(`[Generated Full-Width High-DPI Figure] ${t.name} (${t.w * 3}x${t.h * 3} px)`);
  }
  await ctx.close();
} finally {
  if (browser) await browser.close();
}
process.exit(0);
