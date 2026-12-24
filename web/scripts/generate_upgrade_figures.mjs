/**
 * Generates JCDE V3.1-compliant high-DPI (>=600 DPI equivalent), border-free, zero-embedded-label
 * vector-rasterized PNG figures for the new Pareto Frontier (Fig 7A, 7B) and Ceiling-Breaking
 * Difficulty Scaling + Bin-C Decluttering (Fig 8A, 8B) sections directly from verified JSON logs.
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const ROOT = path.resolve(process.cwd(), '..');
const PARETO_DIR = path.join(ROOT, 'presets', 'training_checkpoints', 'heavy_pareto');
const OUT_DIR = path.join(ROOT, 'overleaf_jcde_submission', 'figures');
fs.mkdirSync(OUT_DIR, { recursive: true });

const part1 = JSON.parse(fs.readFileSync(path.join(PARETO_DIR, 'pareto_and_single_shot.json'), 'utf-8'));
const part2 = JSON.parse(fs.readFileSync(path.join(PARETO_DIR, 'binC_declutter_part2.json'), 'utf-8'));

// Merge into single authoritative report JSON
const merged = {
  ...part1,
  task2ClutterBinCDeclutter_n60: part2.task2ClutterBinCDeclutter_n60
};
fs.writeFileSync(path.join(PARETO_DIR, 'jcde_pareto_and_scaling_report.json'), JSON.stringify(merged, null, 2));

const meta = merged.heavyMeta;
const pT1 = merged.paretoFrontier_n100.baseball;
const pT2 = merged.paretoFrontier_n100.bin_sorting;
const t1Scale = merged.task1DynamicScaling_n100;
const ssClut = merged.task2ClutterSingleShot_n100;
const dcClut = merged.task2ClutterBinCDeclutter_n60;

// Helper for log10 x-axis mapping
const mapLogX = (kb, minLog, maxLog, x0, x1) => x0 + ((Math.log10(kb) - minLog) / (maxLog - minLog)) * (x1 - x0);
const mapY = (val, minV, maxV, yBot, yTop) => yBot - ((val - minV) / (maxV - minV)) * (yBot - yTop);

// ============================================================================
// Figure 7A & 7B: Accuracy-Memory-Latency Pareto Frontier (n = 100 unseen seeds)
// ============================================================================
function buildParetoSvg(taskKey, data, isTask2) {
  const W = 540, H = 370;
  const x0 = 64, x1 = 522, yTop = 36, yBot = 290;
  const minLog = -0.35, maxLog = 4.55; // ~0.45 KB to ~35 MB
  const minY = isTask2 ? 0 : 60, maxY = 105;

  // Explicit collision-free callout label positions (lx, ly, align) with subtle leader lines
  const points = isTask2 ? [
    { key: 'dna', label: 'Digital DNA (912 B)', kb: 0.891, nom: data.dna.nomPct, dr: data.dna.drPct, col: '#0284c7', r: 8.5, lx: 112, ly: 132, align: 'start' },
    { key: 'mlp256', label: 'MLP-256 (284 KB)', kb: 284.03, nom: data.mlp256.nomPct, dr: data.mlp256.drPct, col: '#64748b', r: 6.5, lx: 220, ly: 158, align: 'end' },
    { key: 'lstm128', label: 'LSTM-128 (300 KB)', kb: 300.03, nom: data.lstm128.nomPct, dr: data.lstm128.drPct, col: '#7c3aed', r: 6.5, lx: 245, ly: 66, align: 'end' },
    { key: 'diff_0ms', label: 'Diffusion 1.74M (0 ms)', kb: 6803.03, nom: data.diff_0ms.nomPct, dr: data.diff_0ms.drPct, col: '#d97706', r: 6.5, hollow: true, lx: 382, ly: 56, align: 'end' },
    { key: 'diff_real', label: 'Diffusion (14 ms CPU)', kb: 6803.03, nom: data.diff_real.nomPct, dr: data.diff_real.drPct, col: '#dc2626', r: 7.0, lx: 432, ly: 158, align: 'end' },
    { key: 'act_0ms', label: 'ACT 3.12M (0 ms)', kb: 12206.28, nom: data.act_0ms.nomPct, dr: data.act_0ms.drPct, col: '#0f766e', r: 6.5, hollow: true, lx: 516, ly: 48, align: 'end' },
    { key: 'act_real', label: 'ACT (4 ms CPU)', kb: 12206.28, nom: data.act_real.nomPct, dr: data.act_real.drPct, col: '#047857', r: 6.5, lx: 518, ly: 194, align: 'end' }
  ] : [
    { key: 'dna', label: 'Digital DNA (912 B)', kb: 0.891, nom: data.dna.nomPct, dr: data.dna.drPct, col: '#0284c7', r: 8.5, lx: 112, ly: 118, align: 'start' },
    { key: 'mlp256', label: 'MLP-256 (284 KB)', kb: 284.03, nom: data.mlp256.nomPct, dr: data.mlp256.drPct, col: '#64748b', r: 6.5, lx: 242, ly: 162, align: 'end' },
    { key: 'lstm128', label: 'LSTM-128 (300 KB)', kb: 300.03, nom: data.lstm128.nomPct, dr: data.lstm128.drPct, col: '#7c3aed', r: 6.5, lx: 280, ly: 58, align: 'end' },
    { key: 'diff_0ms', label: 'Diffusion 1.74M (0 ms)', kb: 6803.03, nom: data.diff_0ms.nomPct, dr: data.diff_0ms.drPct, col: '#d97706', r: 6.5, hollow: true, lx: 405, ly: 58, align: 'end' },
    { key: 'diff_real', label: 'Diffusion (14 ms CPU)', kb: 6803.03, nom: data.diff_real.nomPct, dr: data.diff_real.drPct, col: '#dc2626', r: 7.0, lx: 418, ly: 204, align: 'end' },
    { key: 'act_0ms', label: 'ACT 3.12M (0 ms)', kb: 12206.28, nom: data.act_0ms.nomPct, dr: data.act_0ms.drPct, col: '#0f766e', r: 6.5, hollow: true, lx: 518, ly: 58, align: 'end' },
    { key: 'act_real', label: 'ACT (4 ms CPU)', kb: 12206.28, nom: data.act_real.nomPct, dr: data.act_real.drPct, col: '#047857', r: 6.5, lx: 518, ly: 168, align: 'end' }
  ];

  // Grid lines
  const yTicks = isTask2 ? [0, 20, 40, 60, 80, 100] : [60, 70, 80, 90, 100];
  const xTicks = [
    { kb: 1, lbl: '1 KB' }, { kb: 10, lbl: '10 KB' }, { kb: 100, lbl: '100 KB' },
    { kb: 1000, lbl: '1 MB' }, { kb: 10000, lbl: '10 MB' }
  ];

  let svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <rect width="${W}" height="${H}" fill="#ffffff"/>
  <!-- Highlighted Sub-1 KB MCU Zone -->
  <rect x="${x0}" y="${yTop}" width="${(mapLogX(1.0, minLog, maxLog, x0, x1) - x0).toFixed(1)}" height="${yBot - yTop}" fill="#e0f2fe" opacity="0.60"/>
  <text x="${(x0 + 5).toFixed(1)}" y="${yBot - 8}" text-anchor="start" font-size="9.5" font-weight="700" fill="#0369a1">&lt; 1 KB MCU</text>`;

  // Grid
  for (const yt of yTicks) {
    const yy = mapY(yt, minY, maxY, yBot, yTop);
    svg += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x1}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${x0 - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="11.5" fill="#334155">${yt}%</text>`;
  }
  for (const xt of xTicks) {
    const xx = mapLogX(xt.kb, minLog, maxLog, x0, x1);
    svg += `<line x1="${xx.toFixed(1)}" y1="${yTop}" x2="${xx.toFixed(1)}" y2="${yBot}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${yBot + 17}" text-anchor="middle" font-size="11.5" fill="#334155">${xt.lbl}</text>`;
  }

  // Axes
  svg += `<line x1="${x0}" y1="${yBot}" x2="${x1}" y2="${yBot}" stroke="#1e293b" stroke-width="1.5"/>
  <line x1="${x0}" y1="${yTop}" x2="${x0}" y2="${yBot}" stroke="#1e293b" stroke-width="1.5"/>`;

  // Latency drop arrow for Diffusion (0 ms -> 14 ms real CPU)
  const d0x = mapLogX(6803.03, minLog, maxLog, x0, x1);
  const d0y = mapY(data.diff_0ms.nomPct, minY, maxY, yBot, yTop);
  const dRy = mapY(data.diff_real.nomPct, minY, maxY, yBot, yTop);
  if (Math.abs(dRy - d0y) > 4) {
    svg += `<line x1="${d0x.toFixed(1)}" y1="${(d0y + 6).toFixed(1)}" x2="${d0x.toFixed(1)}" y2="${(dRy - 7).toFixed(1)}" stroke="#dc2626" stroke-width="2" stroke-dasharray="3,2"/>`;
  }

  // Pareto frontier dashed curve connecting Digital DNA to top heavy models (Nominal)
  const dnaX = mapLogX(0.891, minLog, maxLog, x0, x1);
  const dnaY = mapY(data.dna.nomPct, minY, maxY, yBot, yTop);
  const topHeavyY = mapY(Math.max(data.mlp256.nomPct, data.lstm128.nomPct, data.act_0ms.nomPct, data.diff_0ms.nomPct), minY, maxY, yBot, yTop);
  svg += `<line x1="${dnaX.toFixed(1)}" y1="${dnaY.toFixed(1)}" x2="${x1 - 12}" y2="${dnaY.toFixed(1)}" stroke="#0284c7" stroke-width="1.4" stroke-dasharray="5,4" opacity="0.65"/>`;

  // Classical FSM reference line for Task 2
  if (isTask2 && data.fsm) {
    const fsmY = mapY(data.fsm.nomPct, minY, maxY, yBot, yTop);
    svg += `<line x1="${x0}" y1="${fsmY.toFixed(1)}" x2="${x1}" y2="${fsmY.toFixed(1)}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="6,4"/>`;
    svg += `<text x="${x1 - 6}" y="${(fsmY - 6).toFixed(1)}" text-anchor="end" font-size="11" font-weight="700" fill="#64748b">Classical Analytical FSM (0p): ${data.fsm.nomPct}% Nom / ${data.fsm.drPct}% SevDR</text>`;
  }

  // Plot Nominal (circles) & Severe DR (squares) + connectors
  for (const pt of points) {
    const px = mapLogX(pt.kb, minLog, maxLog, x0, x1);
    const pyNom = mapY(pt.nom, minY, maxY, yBot, yTop);
    const pyDr = mapY(pt.dr, minY, maxY, yBot, yTop);
    svg += `<line x1="${px.toFixed(1)}" y1="${pyNom.toFixed(1)}" x2="${px.toFixed(1)}" y2="${pyDr.toFixed(1)}" stroke="${pt.col}" stroke-width="1.3" opacity="0.5"/>`;
    // Severe DR diamond/square
    svg += `<rect x="${(px - 4.2).toFixed(1)}" y="${(pyDr - 4.2).toFixed(1)}" width="8.4" height="8.4" fill="${pt.hollow ? '#ffffff' : pt.col}" stroke="${pt.col}" stroke-width="1.8" transform="rotate(45 ${px.toFixed(1)} ${pyDr.toFixed(1)})"/>`;
    // Nominal circle
    svg += `<circle cx="${px.toFixed(1)}" cy="${pyNom.toFixed(1)}" r="${pt.r}" fill="${pt.hollow ? '#ffffff' : pt.col}" stroke="${pt.col}" stroke-width="2.2"/>`;
    // Clean leader line + non-overlapping callout
    const lEndX = pt.align === 'end' ? pt.lx + 3 : pt.lx - 3;
    const lEndY = pt.ly + 2;
    svg += `<line x1="${px.toFixed(1)}" y1="${pyNom.toFixed(1)}" x2="${lEndX.toFixed(1)}" y2="${lEndY.toFixed(1)}" stroke="${pt.col}" stroke-width="0.9" opacity="0.55"/>`;
    svg += `<text x="${pt.lx.toFixed(1)}" y="${pt.ly.toFixed(1)}" text-anchor="${pt.align}" font-size="9.6" font-weight="700" fill="${pt.col}">${pt.label}</text>`;
    svg += `<text x="${pt.lx.toFixed(1)}" y="${(pt.ly + 11.2).toFixed(1)}" text-anchor="${pt.align}" font-size="9.2" fill="#334155">${pt.nom}% / ${pt.dr}%</text>`;
  }

  // Axis Titles & Legend
  svg += `
  <text x="${(x0 + x1) / 2}" y="${H - 42}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">Model Parameter Storage Footprint (log scale, KB / MB)</text>
  <text x="18" y="${(yTop + yBot) / 2}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a" transform="rotate(-90 18 ${(yTop + yBot) / 2})">Unseen Success Rate (%, n = 100)</text>
  <!-- Bottom compact legend -->
  <circle cx="96" cy="${H - 16}" r="5" fill="#1e293b"/>
  <text x="106" y="${H - 12}" font-size="11" fill="#1e293b">Nominal (filled = real CPU; hollow = 0 ms ideal)</text>
  <rect x="358" y="${H - 20}" width="8" height="8" fill="#1e293b" transform="rotate(45 362 ${H - 16})"/>
  <text x="372" y="${H - 12}" font-size="11" fill="#1e293b">Severe DR (all-geom)</text>
</svg>`;
  return svg;
}

// ============================================================================
// Figure 8A: Task 1 5-Tier Dynamic Stress Scaling (n = 100 / tier)
// ============================================================================
function buildTask1ScalingSvg() {
  const W = 540, H = 370;
  const x0 = 60, x1 = 518, yTop = 30, yBot = 278;
  const series = [
    { key: 'dna', name: 'Digital DNA (912 B, 0.58 µs)', col: '#0284c7', dash: '', w: 3.0 },
    { key: 'lstm128', name: 'LSTM-128 (300 KB)', col: '#7c3aed', dash: '6,3', w: 2.0 },
    { key: 'mlp256', name: 'MLP-256 (284 KB)', col: '#64748b', dash: '3,3', w: 1.9 },
    { key: 'act_real', name: 'ACT 3.12M (4 ms CPU)', col: '#047857', dash: '', w: 2.0 },
    { key: 'diff_0ms', name: 'Diffusion 1.74M (0 ms ideal)', col: '#d97706', dash: '5,3', w: 1.9 },
    { key: 'diff_real', name: 'Diffusion 1.74M (14 ms CPU)', col: '#dc2626', dash: '', w: 2.4 }
  ];
  const tierLabels = ['T1\n1.7–2.3', 'T2\n2.3–3.0', 'T3\n3.0–3.6', 'T4\n3.6–4.2', 'T5\n4.2–4.8'];
  const mapX = (i) => x0 + 28 + (i / 4) * (x1 - x0 - 56);

  let svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <rect width="${W}" height="${H}" fill="#ffffff"/>`;

  for (const yt of [0, 20, 40, 60, 80, 100]) {
    const yy = mapY(yt, 0, 105, yBot, yTop);
    svg += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x1}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${x0 - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="11.5" fill="#334155">${yt}%</text>`;
  }
  for (let i = 0; i < 5; i++) {
    const xx = mapX(i);
    const [l1, l2] = tierLabels[i].split('\n');
    svg += `<line x1="${xx.toFixed(1)}" y1="${yTop}" x2="${xx.toFixed(1)}" y2="${yBot}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${yBot + 16}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">${l1}</text>`;
    svg += `<text x="${xx.toFixed(1)}" y="${yBot + 30}" text-anchor="middle" font-size="10.2" fill="#475569">${l2} m/s</text>`;
  }
  svg += `<line x1="${x0}" y1="${yBot}" x2="${x1}" y2="${yBot}" stroke="#1e293b" stroke-width="1.5"/>
  <line x1="${x0}" y1="${yTop}" x2="${x0}" y2="${yBot}" stroke="#1e293b" stroke-width="1.5"/>`;

  // Shaded 95% Wilson CI band for Digital DNA
  const upper = t1Scale.map((r, i) => `${mapX(i).toFixed(1)},${mapY(r.dna.ci[1], 0, 105, yBot, yTop).toFixed(1)}`).join(' ');
  const lower = [...t1Scale].reverse().map((r, ri) => `${mapX(4 - ri).toFixed(1)},${mapY(r.dna.ci[0], 0, 105, yBot, yTop).toFixed(1)}`).join(' ');
  svg += `<polygon points="${upper} ${lower}" fill="#0284c7" opacity="0.14"/>`;

  for (const s of series) {
    const pts = t1Scale.map((r, i) => `${mapX(i).toFixed(1)},${mapY(r[s.key].pct, 0, 105, yBot, yTop).toFixed(1)}`).join(' ');
    svg += `<polyline fill="none" stroke="${s.col}" stroke-width="${s.w}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} points="${pts}"/>`;
    for (let i = 0; i < 5; i++) {
      const cx = mapX(i), cy = mapY(t1Scale[i][s.key].pct, 0, 105, yBot, yTop);
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${s.key === 'dna' ? 4.4 : 3.4}" fill="${s.col}" stroke="#ffffff" stroke-width="1"/>`;
    }
  }

  // Value callouts for Digital DNA & Diffusion CPU at Tier 1, Tier 3, Tier 5 (non-overlapping with DAgger curves)
  for (const idx of [0, 2, 4]) {
    const cx = mapX(idx);
    const dnaV = t1Scale[idx].dna.pct;
    const diffV = t1Scale[idx].diff_real.pct;
    const topV = Math.max(dnaV, t1Scale[idx].lstm128.pct, t1Scale[idx].mlp256.pct);
    svg += `<text x="${cx.toFixed(1)}" y="${(mapY(topV, 0, 105, yBot, yTop) - 9).toFixed(1)}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0284c7">DNA ${dnaV}%</text>`;
    svg += `<text x="${cx.toFixed(1)}" y="${(mapY(diffV, 0, 105, yBot, yTop) + 15).toFixed(1)}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#dc2626">Diff ${diffV}%</text>`;
  }

  svg += `<text x="${(x0 + x1) / 2}" y="${yBot + 47}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">Progressive Dynamic Stress Tier (Speed, Spin, &amp; Visual Noise)</text>
  <text x="18" y="${(yTop + yBot) / 2}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a" transform="rotate(-90 18 ${(yTop + yBot) / 2})">Unseen Catch Success (%, n = 100 / tier)</text>`;

  // 2-row compact legend at bottom
  series.forEach((s, idx) => {
    const col = idx % 3, row = Math.floor(idx / 3);
    const lx = 26 + col * 172, ly = H - 28 + row * 16;
    svg += `<line x1="${lx}" y1="${ly}" x2="${lx + 18}" y2="${ly}" stroke="${s.col}" stroke-width="${s.w}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    svg += `<text x="${lx + 23}" y="${ly + 3.5}" font-size="9.8" fill="#1e293b">${s.name}</text>`;
  });
  svg += `</svg>`;
  return svg;
}

// ============================================================================
// Figure 8B: Task 2 High-Density Clutter Scaling (K = 2..10): Single-Shot vs Bin-C Decluttering
// ============================================================================
function buildTask2ClutterSvg() {
  const W = 540, H = 370;
  const x0 = 60, x1 = 518, yTop = 30, yBot = 278;
  const ks = [2, 4, 6, 8, 10];
  const mapX = (i) => x0 + 28 + (i / 4) * (x1 - x0 - 56);

  const lines = [
    { name: 'DNA 1-Gene Singul. (912 B)', vals: dcClut.map(r => r.dna_1gene_912B.pct), ci: dcClut.map(r => r.dna_1gene_912B.ci), col: '#0369a1', dash: '', w: 2.9, fillBand: true },
    { name: 'DNA 2-Gene Bin-C (1.8 KB)', vals: dcClut.map(r => r.dna_2gene_1824B.pct), col: '#0ea5e9', dash: '6,3', w: 2.4 },
    { name: 'LSTM-128 2-Sk. Bin-C (600 KB)', vals: dcClut.map(r => r.lstm128_2skill.pct), col: '#7c3aed', dash: '3,3', w: 2.1 },
    { name: 'ACT 1-Sk. Singul. (12.2 MB)', vals: dcClut.map(r => r.act_1skill.pct), col: '#047857', dash: '5,3', w: 2.0 },
    { name: 'DNA Single-Shot (912 B)', vals: ssClut.map(r => r.dna.pct), col: '#dc2626', dash: '', w: 2.3 },
    { name: 'Classical FSM Single-Shot', vals: ssClut.map(r => r.fsm.pct), col: '#94a3b8', dash: '2,3', w: 1.8 }
  ];

  let svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <rect width="${W}" height="${H}" fill="#ffffff"/>`;

  for (const yt of [0, 20, 40, 60, 80, 100]) {
    const yy = mapY(yt, 0, 105, yBot, yTop);
    svg += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x1}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${x0 - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="11.5" fill="#334155">${yt}%</text>`;
  }
  for (let i = 0; i < 5; i++) {
    const xx = mapX(i);
    svg += `<line x1="${xx.toFixed(1)}" y1="${yTop}" x2="${xx.toFixed(1)}" y2="${yBot}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${yBot + 17}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">K = ${ks[i]}</text>`;
    svg += `<text x="${xx.toFixed(1)}" y="${yBot + 31}" text-anchor="middle" font-size="10.2" fill="#475569">(${ks[i] + 1} balls)</text>`;
  }
  svg += `<line x1="${x0}" y1="${yBot}" x2="${x1}" y2="${yBot}" stroke="#1e293b" stroke-width="1.5"/>
  <line x1="${x0}" y1="${yTop}" x2="${x0}" y2="${yBot}" stroke="#1e293b" stroke-width="1.5"/>`;

  // Shaded 95% Wilson CI band for DNA 2-Gene Bin-C
  const bLine = lines[0];
  const up = bLine.ci.map((c, i) => `${mapX(i).toFixed(1)},${mapY(c[1], 0, 105, yBot, yTop).toFixed(1)}`).join(' ');
  const lo = [...bLine.ci].reverse().map((c, ri) => `${mapX(4 - ri).toFixed(1)},${mapY(c[0], 0, 105, yBot, yTop).toFixed(1)}`).join(' ');
  svg += `<polygon points="${up} ${lo}" fill="#0284c7" opacity="0.14"/>`;

  for (const ln of lines) {
    const pts = ln.vals.map((v, i) => `${mapX(i).toFixed(1)},${mapY(v, 0, 105, yBot, yTop).toFixed(1)}`).join(' ');
    svg += `<polyline fill="none" stroke="${ln.col}" stroke-width="${ln.w}" ${ln.dash ? `stroke-dasharray="${ln.dash}"` : ''} points="${pts}"/>`;
    for (let i = 0; i < 5; i++) {
      const cx = mapX(i), cy = mapY(ln.vals[i], 0, 105, yBot, yTop);
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${ln.fillBand ? 4.4 : 3.4}" fill="${ln.col}" stroke="#ffffff" stroke-width="1"/>`;
    }
  }

  // Value callouts at K=4, K=6, K=8, K=10 for DNA Interactive vs DNA Single-Shot
  for (const idx of [1, 2, 3, 4]) {
    const cx = mapX(idx);
    const vBest = Math.max(lines[0].vals[idx], lines[1].vals[idx]);
    const vSs = lines[4].vals[idx];
    svg += `<text x="${cx.toFixed(1)}" y="${(mapY(vBest, 0, 105, yBot, yTop) - 9).toFixed(1)}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0369a1">${vBest}%</text>`;
    const ssDy = idx === 4 ? -9 : 15;
    svg += `<text x="${cx.toFixed(1)}" y="${(mapY(vSs, 0, 105, yBot, yTop) + ssDy).toFixed(1)}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#dc2626">${vSs}%</text>`;
  }

  svg += `<text x="${(x0 + x1) / 2}" y="${yBot + 47}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">Red Distractor Density inside 30 × 30 cm Source Bin A (K)</text>
  <text x="18" y="${(yTop + yBot) / 2}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a" transform="rotate(-90 18 ${(yTop + yBot) / 2})">Blue Target Sorting Success (%)</text>`;

  lines.forEach((s, idx) => {
    const col = idx % 3, row = Math.floor(idx / 3);
    const lx = 18 + col * 176, ly = H - 28 + row * 16;
    svg += `<line x1="${lx}" y1="${ly}" x2="${lx + 16}" y2="${ly}" stroke="${s.col}" stroke-width="${s.w}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    svg += `<text x="${lx + 21}" y="${ly + 3.5}" font-size="9.5" fill="#1e293b">${s.name}</text>`;
  });
  svg += `</svg>`;
  return svg;
}

const targets = [
  { name: 'fig_7_A.png', svg: buildParetoSvg('baseball', pT1, false), w: 540, h: 370 },
  { name: 'fig_7_B.png', svg: buildParetoSvg('bin_sorting', pT2, true), w: 540, h: 370 },
  { name: 'fig_8_A.png', svg: buildTask1ScalingSvg(), w: 540, h: 370 },
  { name: 'fig_8_B.png', svg: buildTask2ClutterSvg(), w: 540, h: 370 }
];

let browser;
try {
  try { browser = await chromium.launch({ channel: 'msedge', headless: true }); }
  catch { browser = await chromium.launch({ channel: 'chrome', headless: true }); }
  const ctx = await browser.newContext({ viewport: { width: 800, height: 600 }, deviceScaleFactor: 4 });
  const page = await ctx.newPage();
  for (const t of targets) {
    await page.setViewportSize({ width: t.w, height: t.h });
    await page.setContent(`<!doctype html><html><body style="margin:0;padding:0;background:#fff;">${t.svg}</body></html>`);
    await page.screenshot({ path: path.join(OUT_DIR, t.name) });
    console.log(`[Generated High-DPI Figure] ${t.name} (${t.w * 4}x${t.h * 4} px)`);
  }
  await ctx.close();
} finally {
  if (browser) await browser.close();
}
process.exit(0);
