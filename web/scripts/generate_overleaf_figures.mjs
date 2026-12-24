/**
 * Generates Oxford JCDE V3.1 Checklist-compliant figures & Graphical Abstract:
 *   - Border-free figures, zero white text on dark backgrounds (Checklist C.3.1.7, C.3.1.8)
 *   - Individual subfigure files with ZERO embedded (A)/(B) labels (Checklist C.3.1.10, D.6.6, D.6.7):
 *       fig_1.png, fig_2_A.png, fig_2_B.png, fig_3_A.png, fig_3_B.png,
 *       fig_4_A.png, fig_4_B.png, fig_5_A.png, fig_5_B.png, fig_6_A.png, fig_6_B.png
 *   - High-resolution (line art >= 600 DPI equivalent at print column width)
 *   - Graphical_abstract.png (2500x1000 px, exact 5:2 aspect ratio, 300 DPI, Arial font,
 *     no "Graphical Abstract" title, no outer border) + Graphical_abstract.pdf (A4 portrait)
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const ROOT = path.resolve(process.cwd(), '..');
const CKPT = path.join(ROOT, 'presets', 'training_checkpoints');
const STAGE3 = path.join(CKPT, 'stage3_upgrades');
const REV = path.join(CKPT, 'jcde_revision');
const SRC_VIDS = path.join(ROOT, 'videos');
const SUB_DIR = path.join(ROOT, 'overleaf_jcde_submission');
const OUT_DIR = path.join(SUB_DIR, 'figures');
fs.mkdirSync(OUT_DIR, { recursive: true });

// Preserve existing Round-3 / Pareto figures (fig_arch_compare, fig_ablation, fig_7, fig_8, fig_9)
for (const old of ['graphical_abstract.png', 'graphical_abstract.pdf']) {
  const p = path.join(SUB_DIR, old);
  if (fs.existsSync(p)) fs.unlinkSync(p);
}

const base7 = JSON.parse(fs.readFileSync(path.join(CKPT, 'jcde_v2_baseball_7models.json'), 'utf-8'));
const bin7 = JSON.parse(fs.readFileSync(path.join(CKPT, 'jcde_v2_bin_sorting_7models.json'), 'utf-8'));
const s3Final = JSON.parse(fs.readFileSync(path.join(STAGE3, 'jcde_stage3_final_verification.json'), 'utf-8'));
const revRep = JSON.parse(fs.readFileSync(path.join(REV, 'jcde_revision_eval_report.json'), 'utf-8'));

const parsePct = (s) => {
  if (typeof s === 'number') return s;
  const m = String(s).match(/\(([\d.]+)%\)/);
  return m ? Number(m[1]) : 0;
};

// ============================================================================
// Fig 1: Border-free, light-header (NO white text on dark background!), large Arial fonts
// Canvas 800x552 rendered at dpr=4 -> 3200x2208 px (> 450 DPI across 6.5 in print width)
// ============================================================================
const fig1ArchSvg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="800" height="552" viewBox="0 0 800 552" font-family="Arial, Helvetica, sans-serif">
  <defs>
    <marker id="arrDark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e293b"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0369a1"/>
    </marker>
    <marker id="arrGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#047857"/>
    </marker>
  </defs>
  <rect width="800" height="552" fill="#ffffff"/>

  <!-- Box 1: Plant & Sensing -->
  <rect x="10" y="10" width="328" height="232" rx="8" fill="#ffffff" stroke="#334155" stroke-width="1.8"/>
  <rect x="10" y="10" width="328" height="36" rx="8" fill="#e2e8f0" stroke="#334155" stroke-width="1.8"/>
  <text x="174" y="34" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">1. 500 Hz Plant &amp; Sensing</text>
  <text x="24" y="70" font-size="14.5" font-weight="700" fill="#0f172a">21-DoF Anthropomorphic Robot</text>
  <text x="24" y="93" font-size="13.8" fill="#1e293b">• 6-DoF UR5e arm + 15-DoF 5-finger hand</text>
  <text x="24" y="115" font-size="13.8" fill="#1e293b">• MuJoCo RK4 (dt = 2 ms), solid contact</text>
  <line x1="24" y1="130" x2="324" y2="130" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="24" y="153" font-size="14.5" font-weight="700" fill="#0f172a">Shared 18D Observation (s_t ∈ ℝ¹⁸)</text>
  <text x="24" y="176" font-size="13.8" fill="#1e293b">• Noisy 3D vision (0–25 mm σ) &amp; looming</text>
  <text x="24" y="198" font-size="13.8" fill="#1e293b">• Joint proprioception &amp; 6-part tactile</text>
  <text x="24" y="224" font-size="13.2" font-style="italic" fill="#0369a1">Identical interface across all evaluated policies</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="338" y1="126" x2="394" y2="126" stroke="#1e293b" stroke-width="2.4" marker-end="url(#arrDark)"/>
  <text x="366" y="114" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">s_t</text>

  <!-- Box 2: Digital DNA Core -->
  <rect x="400" y="10" width="390" height="232" rx="8" fill="#ffffff" stroke="#0369a1" stroke-width="2.2"/>
  <rect x="400" y="10" width="390" height="36" rx="8" fill="#dbeafe" stroke="#0369a1" stroke-width="2.2"/>
  <text x="595" y="34" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0c4a6e">2. Digital DNA Core (728 Params)</text>

  <rect x="414" y="58" width="362" height="58" rx="6" fill="#ffffff" stroke="#0284c7" stroke-width="1.4"/>
  <text x="426" y="78" font-size="14" font-weight="700" fill="#0369a1">Dual-Timescale Soma (N = 16)</text>
  <text x="426" y="103" font-size="13.2" font-family="Courier New, monospace" font-weight="700" fill="#0f172a">τ_m ⊙ dv/dt = -v + tanh(W_p·s + W_m·h + b)</text>

  <rect x="414" y="124" width="362" height="56" rx="6" fill="#ffffff" stroke="#0f766e" stroke-width="1.4"/>
  <text x="426" y="144" font-size="14" font-weight="700" fill="#0f766e">Slow Eligibility Latch (M = 8)</text>
  <text x="426" y="168" font-size="13.2" font-family="Courier New, monospace" font-weight="700" fill="#0f172a">dh/dt = -α ⊙ h + β ⊙ tanh(W_e·v + c)</text>

  <rect x="414" y="188" width="362" height="40" rx="6" fill="#f0f9ff" stroke="#0369a1" stroke-width="1.4"/>
  <text x="595" y="213" text-anchor="middle" font-size="13.8" font-weight="700" fill="#0c4a6e">Readout: o_t = tanh(W_out·v + b_out) ∈ [-1,1]⁸</text>

  <!-- Arrow 2 -> 3 -->
  <line x1="595" y1="242" x2="595" y2="298" stroke="#0369a1" stroke-width="2.4" marker-end="url(#arrBlue)"/>
  <text x="608" y="276" text-anchor="start" font-size="14.5" font-weight="700" fill="#0369a1">o_t (1,536 FLOPs)</text>

  <!-- Box 3: 21-DoF Motor Decoder -->
  <rect x="400" y="304" width="390" height="238" rx="8" fill="#ffffff" stroke="#334155" stroke-width="1.8"/>
  <rect x="400" y="304" width="390" height="36" rx="8" fill="#e2e8f0" stroke="#334155" stroke-width="1.8"/>
  <text x="595" y="328" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">3. 21-DoF Synergy Motor Decoder</text>

  <text x="416" y="364" font-size="14.5" font-weight="700" fill="#0f172a">6-DoF Operational-Space Arm</text>
  <text x="416" y="388" font-size="13.5" font-family="Courier New, monospace" font-weight="700" fill="#1e293b">τ_arm = qfrc_bias + J_pᵀ F_imp + τ_post</text>
  <text x="416" y="411" font-size="13.8" fill="#334155">• Residual tracking, cushioning &amp; wrist roll</text>
  <line x1="416" y1="425" x2="774" y2="425" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="416" y="449" font-size="14.5" font-weight="700" fill="#0f172a">15-DoF Five-Finger Hand Synergy</text>
  <text x="416" y="472" font-size="13.8" fill="#1e293b">• Closure c, thumb opposition &amp; wrap bias</text>
  <text x="416" y="494" font-size="13.8" fill="#1e293b">• Variable stiffness PD (+640 alg. FLOPs)</text>
  <text x="416" y="520" font-size="13.2" font-style="italic" fill="#0369a1">Torque-limited actuation at 500 Hz</text>

  <!-- Feedback Arrow 3 -> 1 -->
  <path d="M 400 356 L 366 356 L 366 271 L 174 271 L 174 248" fill="none" stroke="#1e293b" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arrDark)"/>
  <rect x="188" y="255" width="166" height="28" rx="4" fill="#ffffff" stroke="#64748b" stroke-width="1.2"/>
  <text x="271" y="274" text-anchor="middle" font-size="13.8" font-weight="700" fill="#0f172a">τ_arm, τ_hand (500 Hz)</text>

  <!-- Box 4: Offline Co-Design & C99 Firmware -->
  <rect x="10" y="304" width="328" height="238" rx="8" fill="#ffffff" stroke="#047857" stroke-width="2"/>
  <rect x="10" y="304" width="328" height="36" rx="8" fill="#d1fae5" stroke="#047857" stroke-width="2"/>
  <text x="174" y="328" text-anchor="middle" font-size="15.5" font-weight="700" fill="#064e3b">4. SPG-NES &amp; C99 Firmware</text>

  <text x="24" y="364" font-size="14.5" font-weight="700" fill="#78350f">Offline Evolutionary Co-Design</text>
  <text x="24" y="387" font-size="13.8" fill="#1e293b">• Antithetic SPG-NES (D = 696 weights)</text>
  <text x="24" y="409" font-size="13.8" fill="#1e293b">• Closed-loop DR + L2 weight bounding</text>
  <line x1="24" y1="425" x2="324" y2="425" stroke="#a7f3d0" stroke-width="1.3"/>
  <text x="24" y="449" font-size="14.5" font-weight="700" fill="#065f46">Zero-Dependency ISO C99 Core</text>
  <text x="24" y="473" font-size="14.2" font-weight="700" fill="#047857">• 912 B W8A32 Flash (2,912 B FP32)</text>
  <text x="24" y="496" font-size="13.8" fill="#0f172a">• 96 B state / 200 B static stack SRAM</text>
  <text x="24" y="520" font-size="13.2" fill="#0f172a">• Zero malloc · Accuracy-preserving 100% / 90%</text>

  <!-- Arrow 4 -> 2 -->
  <path d="M 338 432 L 382 432 L 382 182 L 394 182" fill="none" stroke="#047857" stroke-width="2.2" stroke-dasharray="5,3" marker-end="url(#arrGreen)"/>
</svg>`;

// ============================================================================
// Fig 2A & 2B: Clean studio-light 3D snapshots (ZERO embedded labels, ZERO UI clutter)
// ============================================================================
const fig2aSrc = fs.existsSync(path.join(SRC_VIDS, 'fig2a_studio_clean.png'))
  ? path.join(SRC_VIDS, 'fig2a_studio_clean.png')
  : path.join(SRC_VIDS, '01_baseball_catch_t1_vs_t2_preview.png');
const fig2bSrc = fs.existsSync(path.join(SRC_VIDS, 'fig2b_studio_clean.png'))
  ? path.join(SRC_VIDS, 'fig2b_studio_clean.png')
  : path.join(SRC_VIDS, '02_bin_sorting_blue_pick_and_place_preview.png');
fs.copyFileSync(fig2aSrc, path.join(OUT_DIR, 'fig_2_A.png'));
fs.copyFileSync(fig2bSrc, path.join(OUT_DIR, 'fig_2_B.png'));
console.log('[Figure Copied] fig_2_A.png & fig_2_B.png');

// ============================================================================
// Fig 3A & 3B: Border-free individual bar charts (NO (A)/(B) inside image!)
// ============================================================================
function buildFig3PanelSvg(vals) {
  const W = 450, H = 340;
  const shortLabels = ['Digital\nDNA', 'Classical\nFSM', 'Compact\nGRU', 'Compact\nMLP', 'Standard\nMLP', 'MLP\n(PPO)', 'DNA\n(Sparse)'];
  const colors = ['#0284c7', '#64748b', '#94a3b8', '#0ea5e9', '#d97706', '#dc2626', '#0d9488'];
  const ml = 58, mr = 14, mt = 24, mb = 56;
  const cw = W - ml - mr, ch = H - mt - mb;
  let g = `<?xml version="1.0" encoding="UTF-8"?><svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif"><rect width="${W}" height="${H}" fill="#ffffff"/>`;
  // Left & bottom axes only (border-free per Checklist C.3.1.7)
  g += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ch}" stroke="#1e293b" stroke-width="1.4"/>`;
  g += `<line x1="${ml}" y1="${mt + ch}" x2="${ml + cw}" y2="${mt + ch}" stroke="#1e293b" stroke-width="1.4"/>`;
  for (let pct = 0; pct <= 100; pct += 20) {
    const y = mt + ch - (pct / 100) * ch;
    if (pct > 0) g += `<line x1="${ml}" y1="${y}" x2="${ml + cw}" y2="${y}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>`;
    g += `<text x="${ml - 8}" y="${y + 4.5}" text-anchor="end" font-size="12.5" fill="#1e293b">${pct}%</text>`;
  }
  const bw = cw / vals.length;
  vals.forEach((v, i) => {
    const x = ml + i * bw + bw * 0.14;
    const w = bw * 0.72;
    const h = (v / 100) * ch;
    const y = mt + ch - h;
    const isProp = i === 0;
    g += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${Math.max(2, h).toFixed(1)}" fill="${colors[i]}" rx="2" stroke="${isProp ? '#0c4a6e' : 'none'}" stroke-width="${isProp ? 1.6 : 0}"/>`;
    g += `<text x="${(x + w / 2).toFixed(1)}" y="${(y - 6).toFixed(1)}" text-anchor="middle" font-size="12.5" font-weight="${isProp ? '700' : '600'}" fill="${isProp ? '#0369a1' : '#0f172a'}">${v.toFixed(0)}%</text>`;
    shortLabels[i].split('\n').forEach((ln, li) => {
      g += `<text x="${(x + w / 2).toFixed(1)}" y="${mt + ch + 18 + li * 15}" text-anchor="middle" font-size="12" font-weight="${isProp ? '700' : '400'}" fill="#0f172a">${ln}</text>`;
    });
  });
  g += `<text x="${-mt - ch / 2}" y="17" transform="rotate(-90)" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Unseen Success Rate (%)</text>`;
  g += `</svg>`;
  return g;
}

// ============================================================================
// Fig 4A & 4B: Border-free individual DR line charts (NO (A)/(B) inside image!)
// ============================================================================
function buildFig4PanelSvg(task) {
  const W = 450, H = 350;
  const rows = s3Final.drTable.filter((r) => r.Task === task);
  const series = {
    dna: rows.map((r) => parsePct(r.DNA_761p)),
    cls: rows.map((r) => parsePct(r.Classical_0p)),
    mlp: rows.map((r) => parsePct(r.StdMLP_5900p))
  };
  const regimes = ['Nominal\n(0 mm)', 'Moderate DR\n(0.75f, 10 mm)', 'Severe DR\n(0.65f, 15 mm)'];
  const ml = 58, mr = 22, mt = 46, mb = 56;
  const cw = W - ml - mr, ch = H - mt - mb;
  let g = `<?xml version="1.0" encoding="UTF-8"?><svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif"><rect width="${W}" height="${H}" fill="#ffffff"/>`;
  // Compact clean inline legend at top (border-free)
  g += `<g transform="translate(56,10)">
    <line x1="0" y1="8" x2="22" y2="8" stroke="#0284c7" stroke-width="3"/><text x="27" y="12" font-size="11.8" font-weight="700" fill="#0284c7">Digital DNA</text>
    <line x1="112" y1="8" x2="134" y2="8" stroke="#d97706" stroke-width="3" stroke-dasharray="3,3"/><text x="139" y="12" font-size="11.8" font-weight="600" fill="#b45309">Std. MLP</text>
    <line x1="210" y1="8" x2="232" y2="8" stroke="#64748b" stroke-width="3" stroke-dasharray="6,4"/><text x="237" y="12" font-size="11.8" font-weight="600" fill="#475569">Classical FSM</text>
  </g>`;
  g += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ch}" stroke="#1e293b" stroke-width="1.4"/>`;
  g += `<line x1="${ml}" y1="${mt + ch}" x2="${ml + cw}" y2="${mt + ch}" stroke="#1e293b" stroke-width="1.4"/>`;
  for (let pct = 0; pct <= 100; pct += 20) {
    const y = mt + ch - (pct / 100) * ch;
    if (pct > 0) g += `<line x1="${ml}" y1="${y}" x2="${ml + cw}" y2="${y}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>`;
    g += `<text x="${ml - 8}" y="${y + 4.5}" text-anchor="end" font-size="12.5" fill="#1e293b">${pct}%</text>`;
  }
  const xs = [ml + cw * 0.14, ml + cw * 0.50, ml + cw * 0.86];
  regimes.forEach((lbl, i) => {
    lbl.split('\n').forEach((ln, li) => {
      g += `<text x="${xs[i]}" y="${mt + ch + 18 + li * 15}" text-anchor="middle" font-size="12" font-weight="${li === 0 ? '700' : '400'}" fill="#0f172a">${ln}</text>`;
    });
  });
  const plotLine = (vals, color, dash, dyFn) => {
    const pts = vals.map((v, i) => `${xs[i]},${mt + ch - (v / 100) * ch}`).join(' ');
    g += `<polyline fill="none" stroke="${color}" stroke-width="3.2" stroke-dasharray="${dash}" points="${pts}"/>`;
    vals.forEach((v, i) => {
      const y = mt + ch - (v / 100) * ch;
      const dyOff = typeof dyFn === 'function' ? dyFn(v, i) : dyFn;
      g += `<circle cx="${xs[i]}" cy="${y}" r="5.2" fill="${color}" stroke="#ffffff" stroke-width="1.5"/>`;
      g += `<text x="${xs[i]}" y="${y + dyOff}" text-anchor="middle" font-size="12.5" font-weight="700" fill="${color}">${v.toFixed(0)}%</text>`;
    });
  };
  plotLine(series.cls, '#64748b', '6,4', (v) => (v === 0 ? -24 : -13));
  plotLine(series.mlp, '#d97706', '3,3', (v) => (v === 0 ? -10 : 20));
  plotLine(series.dna, '#0284c7', '', -12);
  g += `<text x="${-mt - ch / 2}" y="17" transform="rotate(-90)" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Unseen Success Rate (%)</text>`;
  g += `</svg>`;
  return g;
}

// ============================================================================
// Fig 5A & 5B: Border-free individual latency panels (NO (A)/(B) inside image!)
// ============================================================================
function buildFig5PanelSvg(bArr, sArr, showEnergy) {
  const W = 450, H = 356;
  const labels = ['0 ms', '10 ms', '20 ms', '35 ms', '100 ms'];
  const ml = 56, mr = showEnergy ? 60 : 18, mt = 46, mb = 52;
  const cw = W - ml - mr, ch = H - mt - mb;
  let g = `<?xml version="1.0" encoding="UTF-8"?><svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif"><rect width="${W}" height="${H}" fill="#ffffff"/>`;
  // Legend
  if (showEnergy) {
    g += `<g transform="translate(40,10)">
      <line x1="0" y1="8" x2="20" y2="8" stroke="#0284c7" stroke-width="3"/><text x="25" y="12" font-size="11.5" font-weight="700" fill="#0284c7">Task 1</text>
      <line x1="80" y1="8" x2="100" y2="8" stroke="#0d9488" stroke-width="3" stroke-dasharray="5,3"/><text x="105" y="12" font-size="11.5" font-weight="600" fill="#0f766e">Task 2</text>
      <rect x="162" y="2" width="15" height="12" fill="rgba(239,68,68,0.16)" stroke="#dc2626"/><text x="182" y="12" font-size="11.5" font-weight="600" fill="#dc2626">Task 1 Energy (log10 J)</text>
    </g>`;
  } else {
    g += `<g transform="translate(54,10)">
      <line x1="0" y1="8" x2="22" y2="8" stroke="#0284c7" stroke-width="3"/><text x="28" y="12" font-size="12" font-weight="700" fill="#0284c7">Task 1 (Catching)</text>
      <line x1="158" y1="8" x2="180" y2="8" stroke="#0d9488" stroke-width="3" stroke-dasharray="5,3"/><text x="186" y="12" font-size="12" font-weight="600" fill="#0f766e">Task 2 (Bin Sorting)</text>
    </g>`;
  }
  g += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ch}" stroke="#1e293b" stroke-width="1.4"/>`;
  g += `<line x1="${ml}" y1="${mt + ch}" x2="${ml + cw}" y2="${mt + ch}" stroke="#1e293b" stroke-width="1.4"/>`;
  if (showEnergy) g += `<line x1="${ml + cw}" y1="${mt}" x2="${ml + cw}" y2="${mt + ch}" stroke="#dc2626" stroke-width="1.2"/>`;
  for (let pct = 0; pct <= 100; pct += 20) {
    const y = mt + ch - (pct / 100) * ch;
    if (pct > 0) g += `<line x1="${ml}" y1="${y}" x2="${ml + cw}" y2="${y}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>`;
    g += `<text x="${ml - 8}" y="${y + 4.5}" text-anchor="end" font-size="12.2" fill="#0369a1">${pct}%</text>`;
  }
  const xs = labels.map((_, i) => ml + 22 + (i / (labels.length - 1)) * (cw - 44));
  labels.forEach((lbl, i) => {
    g += `<text x="${xs[i]}" y="${mt + ch + 20}" text-anchor="middle" font-size="12.2" font-weight="${i === 0 ? '700' : '400'}" fill="#0f172a">${lbl}</text>`;
  });
  g += `<text x="${ml + cw / 2}" y="${mt + ch + 42}" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Inference / Control Delay</text>`;
  if (showEnergy) {
    const sup = ['¹', '²', '³', '⁴'];
    for (let ePow = 1; ePow <= 4; ePow++) {
      const y = mt + ch - ((ePow - 1) / 3) * ch;
      g += `<text x="${ml + cw + 6}" y="${y + 4}" text-anchor="start" font-size="11.8" fill="#dc2626">10${sup[ePow - 1]} J</text>`;
    }
    bArr.forEach((r, i) => {
      const lp = Math.max(0, Math.min(3, Math.log10(Math.max(10, r.meanE_J)) - 1));
      const bh = (lp / 3) * ch;
      const by = mt + ch - bh;
      g += `<rect x="${xs[i] - 14}" y="${by}" width="28" height="${bh}" fill="rgba(239,68,68,0.16)" stroke="#dc2626" stroke-width="1.2" rx="2"/>`;
      g += `<text x="${xs[i]}" y="${by - 4}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#dc2626">${Math.round(r.meanE_J)}J</text>`;
    });
  }
  const plot = (arr, color, dash, posFn) => {
    const pts = arr.map((r, i) => `${xs[i]},${mt + ch - (r.accuracyPct / 100) * ch}`).join(' ');
    g += `<polyline fill="none" stroke="${color}" stroke-width="3.0" stroke-dasharray="${dash}" points="${pts}"/>`;
    arr.forEach((r, i) => {
      const y = mt + ch - (r.accuracyPct / 100) * ch;
      const { dx = 0, dy = -11 } = posFn(r, i);
      g += `<circle cx="${xs[i]}" cy="${y}" r="5" fill="${color}" stroke="#ffffff" stroke-width="1.5"/>`;
      g += `<text x="${xs[i] + dx}" y="${y + dy}" text-anchor="middle" font-size="12" font-weight="700" fill="${color}">${r.accuracyPct}%</text>`;
    });
  };
  plot(bArr, '#0284c7', '', (r, i) => {
    if (!showEnergy) return i >= 3 ? { dx: 14, dy: -11 } : { dx: 0, dy: -11 };
    return i === 2 ? { dx: 16, dy: -9 } : { dx: 0, dy: -11 };
  });
  plot(sArr, '#0d9488', '5,3', (r, i) => {
    if (!showEnergy) return i <= 2 ? { dx: 0, dy: 20 } : { dx: 0, dy: -12 };
    if (i === 0) return { dx: 18, dy: 14 };
    if (i === 1) return { dx: -16, dy: 16 };
    if (i === 2) return { dx: 0, dy: -11 };
    return { dx: 0, dy: -25 };
  });
  g += `<text x="${-mt - ch / 2}" y="17" transform="rotate(-90)" text-anchor="middle" font-size="13" font-weight="700" fill="#0369a1">Unseen Success Rate (%)</text>`;
  g += `</svg>`;
  return g;
}

// ============================================================================
// Fig 6A & 6B: Border-free individual quantization charts (NO (A)/(B) inside image!)
// ============================================================================
function buildFig6PanelSvg(task) {
  const W = 440, H = 342;
  const rows = s3Final.quantRows.filter((r) => r.Task === task);
  const ml = 58, mr = 16, mt = 38, mb = 64;
  const cw = W - ml - mr, ch = H - mt - mb;
  const maxPct = 112;
  let g = `<?xml version="1.0" encoding="UTF-8"?><svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif"><rect width="${W}" height="${H}" fill="#ffffff"/>`;
  g += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ch}" stroke="#1e293b" stroke-width="1.4"/>`;
  g += `<line x1="${ml}" y1="${mt + ch}" x2="${ml + cw}" y2="${mt + ch}" stroke="#1e293b" stroke-width="1.4"/>`;
  for (let pct = 0; pct <= 100; pct += 20) {
    const y = mt + ch - (pct / maxPct) * ch;
    if (pct > 0) g += `<line x1="${ml}" y1="${y.toFixed(1)}" x2="${ml + cw}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>`;
    g += `<text x="${ml - 8}" y="${(y + 4.5).toFixed(1)}" text-anchor="end" font-size="12.5" fill="#1e293b">${pct}%</text>`;
  }
  const cols = ['#475569', '#0284c7', '#059669'];
  const labels = ['FP64 Ref.', 'FP32 (C99)', 'W8A32 INT8'];
  const bw = cw / 3;
  rows.forEach((r, i) => {
    const v = parsePct(r.Unseen_20);
    const x = ml + i * bw + bw * 0.20;
    const w = bw * 0.60;
    const h = (v / maxPct) * ch;
    const y = mt + ch - h;
    g += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" fill="${cols[i]}" rx="3"/>`;
    g += `<text x="${(x + w / 2).toFixed(1)}" y="${(y - 8).toFixed(1)}" text-anchor="middle" font-size="13.5" font-weight="700" fill="${cols[i]}">${v.toFixed(0)}%</text>`;
    g += `<text x="${x + w / 2}" y="${mt + ch + 19}" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">${labels[i]}</text>`;
    g += `<text x="${x + w / 2}" y="${mt + ch + 37}" text-anchor="middle" font-size="12" fill="#334155">${r.FlashBytes.toLocaleString()} B Flash</text>`;
    g += `<text x="${x + w / 2}" y="${mt + ch + 53}" text-anchor="middle" font-size="11.5" fill="#64748b">96 B State SRAM</text>`;
  });
  g += `<text x="${-mt - ch / 2}" y="17" transform="rotate(-90)" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Unseen Accuracy (%)</text>`;
  g += `</svg>`;
  return g;
}

// ============================================================================
// Graphical Abstract: Exact 5:2 Aspect Ratio (1250x500 @ 2x = 2500x1000 px, 300 DPI)
// Checklist D.3.2-D.3.9: Arial font, NO "Graphical Abstract" heading, NO outer border/whitespace
// ============================================================================
const preview1B64 = fs.readFileSync(fig2aSrc).toString('base64');
const preview2B64 = fs.readFileSync(fig2bSrc).toString('base64');

const graphicalAbstractHtml = `<!doctype html>
<html>
<head>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 14px; width: 1250px; height: 500px;
    background: #ffffff;
    font-family: Arial, Helvetica, sans-serif;
    display: grid; grid-template-columns: 1.25fr 1.0fr 1.05fr; gap: 14px;
  }
  .col {
    background: #f8fafc; border-radius: 10px; padding: 12px 14px;
    display: flex; flex-direction: column; justify-content: space-between;
  }
  .col-title { font-size: 17px; font-weight: 700; color: #0f172a; margin-bottom: 8px; padding-bottom: 5px; border-bottom: 2px solid #cbd5e1; }
  .snaps { display: grid; grid-template-columns: 1fr; gap: 8px; flex: 1; }
  .snap { position: relative; border-radius: 7px; overflow: hidden; height: 204px; }
  .snap img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .snap-lbl {
    position: absolute; bottom: 6px; left: 6px;
    background: rgba(255,255,255,0.92); color: #0f172a;
    font-size: 13px; font-weight: 700; padding: 3px 9px; border-radius: 4px;
  }
  .core-card {
    background: #e0f2fe; border-radius: 9px; padding: 12px; text-align: center;
  }
  .core-h { font-size: 28px; font-weight: 700; color: #0369a1; line-height: 1.1; }
  .core-s { font-size: 14px; font-weight: 700; color: #0c4a6e; margin-top: 4px; }
  .chips { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }
  .chip { background: #ffffff; border-radius: 7px; padding: 8px; text-align: center; }
  .chip-t { font-size: 13.5px; font-weight: 700; color: #0369a1; }
  .chip-d { font-size: 12.5px; color: #334155; margin-top: 2px; }
  .flash-card {
    background: #d1fae5; border-radius: 9px; padding: 12px; text-align: center;
  }
  .flash-h { font-size: 25px; font-weight: 700; color: #047857; }
  .flash-s { font-size: 13.5px; font-weight: 700; color: #065f46; margin-top: 4px; }
  .note-box {
    background: #fef3c7; border-radius: 8px; padding: 9px 11px;
    font-size: 13.2px; font-weight: 700; color: #78350f; line-height: 1.35; text-align: center;
  }
  .m { margin-bottom: 10px; }
  .m-top { display: flex; justify-content: space-between; font-size: 14px; font-weight: 700; color: #0f172a; margin-bottom: 4px; }
  .bar-bg { height: 16px; background: #e2e8f0; border-radius: 8px; overflow: hidden; }
  .bar { height: 100%; border-radius: 8px; }
  .m-sub { font-size: 12.5px; color: #334155; margin-top: 3px; }
</style>
</head>
<body>
  <div class="col">
    <div class="col-title">21-DoF Dexterous Manipulation (500 Hz)</div>
    <div class="snaps">
      <div class="snap">
        <img src="data:image/png;base64,${preview1B64}" />
        <div class="snap-lbl">Task 1: Ballistic Catching &amp; 110° Roll</div>
      </div>
      <div class="snap">
        <img src="data:image/png;base64,${preview2B64}" />
        <div class="snap-lbl">Task 2: Color-Selective Solid-Bin Sorting</div>
      </div>
    </div>
  </div>

  <div class="col">
    <div class="col-title">Digital DNA Dual-Timescale Core</div>
    <div class="core-card">
      <div class="core-h">728 Parameters</div>
      <div class="core-s">16 Soma + 8 Memory States · 1,536 FLOPs</div>
      <div class="chips">
        <div class="chip">
          <div class="chip-t">Fast Reflexes</div>
          <div class="chip-d">τ = 2 ms impact</div>
        </div>
        <div class="chip">
          <div class="chip-t">Slow Memory</div>
          <div class="chip-d">τ = 12–50 ms + latch</div>
        </div>
      </div>
    </div>
    <div class="flash-card">
      <div class="flash-h">912 B W8A32 Flash</div>
      <div class="flash-s">96 B State SRAM · Verified ISO C99 Firmware</div>
    </div>
    <div class="note-box">
      Sub-kilobyte embedded motor control paired with high-level semantic planning
    </div>
  </div>

  <div class="col">
    <div class="col-title">Verified Closed-Loop Performance</div>
    <div>
      <div class="m">
        <div class="m-top"><span>Task 1 Unseen Catching</span><span style="color:#0369a1;">100% (20/20)</span></div>
        <div class="bar-bg"><div class="bar" style="width:100%;background:#0284c7;"></div></div>
        <div class="m-sub">vs. Compact MLP 75%, Std MLP 60%, FSM 0%</div>
      </div>
      <div class="m">
        <div class="m-top"><span>Task 2 Selective Sorting</span><span style="color:#0f766e;">90% (18/20)</span></div>
        <div class="bar-bg"><div class="bar" style="width:90%;background:#0d9488;"></div></div>
        <div class="m-sub">vs. Compact MLP 40%, FSM 20%, Std MLP 0%</div>
      </div>
      <div class="m">
        <div class="m-top"><span>Severe Sim-to-Real DR</span><span style="color:#047857;">95% / 90%</span></div>
        <div class="bar-bg"><div class="bar" style="width:92.5%;background:#059669;"></div></div>
        <div class="m-sub">+40% mass, 0.65× friction, 0.85× gain, 15 mm σ</div>
      </div>
      <div class="m" style="margin-bottom:4px;">
        <div class="m-top"><span>Catching @ 35–100 ms</span><span style="color:#dc2626;">55% → 15%</span></div>
        <div class="bar-bg"><div class="bar" style="width:35%;background:#dc2626;"></div></div>
        <div class="m-sub">Sub-ms execution essential for interception</div>
      </div>
    </div>
    <div class="note-box" style="background:#dcfce7;color:#065f46;">
      99.56% smaller than static motor MLPs · 10⁴×–10⁷× smaller than generative models
    </div>
  </div>
</body>
</html>`;

const bVals = base7.comparisonTable.map((r) => parsePct(r.Unseen_20));
const sVals = bin7.comparisonTable.map((r) => parsePct(r.Unseen_20));

const renderList = [
  { out: path.join(OUT_DIR, 'fig_1.png'), html: `<!doctype html><html><body style="margin:0;padding:0;background:#fff;">${fig1ArchSvg}</body></html>`, w: 800, h: 552, dpr: 4 },
  { out: path.join(OUT_DIR, 'fig_3_A.png'), html: `<!doctype html><html><body style="margin:0;padding:0;background:#fff;">${buildFig3PanelSvg(bVals)}</body></html>`, w: 450, h: 340, dpr: 4 },
  { out: path.join(OUT_DIR, 'fig_3_B.png'), html: `<!doctype html><html><body style="margin:0;padding:0;background:#fff;">${buildFig3PanelSvg(sVals)}</body></html>`, w: 450, h: 340, dpr: 4 },
  { out: path.join(OUT_DIR, 'fig_4_A.png'), html: `<!doctype html><html><body style="margin:0;padding:0;background:#fff;">${buildFig4PanelSvg('baseball')}</body></html>`, w: 450, h: 350, dpr: 4 },
  { out: path.join(OUT_DIR, 'fig_4_B.png'), html: `<!doctype html><html><body style="margin:0;padding:0;background:#fff;">${buildFig4PanelSvg('bin_sorting')}</body></html>`, w: 450, h: 350, dpr: 4 },
  { out: path.join(OUT_DIR, 'fig_5_A.png'), html: `<!doctype html><html><body style="margin:0;padding:0;background:#fff;">${buildFig5PanelSvg(revRep.hierLatency.baseball, revRep.hierLatency.bin_sorting, false)}</body></html>`, w: 450, h: 356, dpr: 4 },
  { out: path.join(OUT_DIR, 'fig_5_B.png'), html: `<!doctype html><html><body style="margin:0;padding:0;background:#fff;">${buildFig5PanelSvg(base7.latencySensitivity, bin7.latencySensitivity, true)}</body></html>`, w: 450, h: 356, dpr: 4 },
  { out: path.join(OUT_DIR, 'fig_6_A.png'), html: `<!doctype html><html><body style="margin:0;padding:0;background:#fff;">${buildFig6PanelSvg('baseball')}</body></html>`, w: 440, h: 342, dpr: 4 },
  { out: path.join(OUT_DIR, 'fig_6_B.png'), html: `<!doctype html><html><body style="margin:0;padding:0;background:#fff;">${buildFig6PanelSvg('bin_sorting')}</body></html>`, w: 440, h: 342, dpr: 4 },
  { out: path.join(SUB_DIR, 'Graphical_abstract.png'), html: graphicalAbstractHtml, w: 1250, h: 500, dpr: 2, pdfOut: path.join(SUB_DIR, 'Graphical_abstract.pdf') }
];

let browser;
try {
  try { browser = await chromium.launch({ channel: 'msedge', headless: true }); }
  catch { browser = await chromium.launch({ channel: 'chrome', headless: true }); }
  for (const r of renderList) {
    const ctx = await browser.newContext({ viewport: { width: r.w, height: r.h }, deviceScaleFactor: r.dpr });
    const p = await ctx.newPage();
    await p.setContent(r.html);
    await p.screenshot({ path: r.out });
    if (r.pdfOut) {
      // Embed the 5:2 Graphical Abstract cleanly centered on an A4 portrait PDF page
      const gaB64 = fs.readFileSync(r.out).toString('base64');
      const pdfPage = await ctx.newPage();
      await pdfPage.setContent(`<!doctype html><html><body style="margin:0;padding:0;display:flex;align-items:center;justify-content:center;width:100vw;height:100vh;background:#fff;"><img src="data:image/png;base64,${gaB64}" style="width:100%;height:auto;display:block;"/></body></html>`);
      await pdfPage.pdf({ path: r.pdfOut, format: 'A4', printBackground: true, margin: { top: '20mm', bottom: '20mm', left: '12mm', right: '12mm' } });
      console.log(`[Graphical Abstract PDF] ${path.basename(r.pdfOut)} (A4 portrait, 5:2 graphic)`);
    }
    await ctx.close();
    console.log(`[Figure Generated] ${path.basename(r.out)} (${r.w * r.dpr}x${r.h * r.dpr})`);
  }
} finally {
  if (browser) await browser.close();
}
process.exit(0);
