/**
 * Generates Task 1 Publication-Quality Structural Comparison Figure (300+ DPI, 2400x1600 px)
 * following JCDE V3.1 guidelines (high-contrast light background, border-free, zero embedded
 * (A)/(B) labels — subcaption renders (A)/(B) below each panel):
 *   - figures/fig_arch_compare_A.png : Architectural & Timescale Comparison (4 rows)
 *   - figures/fig_arch_compare_B.png : Internal Dual-Timescale Circuit & Modular Gene Bank
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const ROOT = path.resolve(process.cwd(), '..');
const OUT_DIR = path.join(ROOT, 'overleaf_jcde_submission', 'figures');
fs.mkdirSync(OUT_DIR, { recursive: true });

// ============================================================================
// Panel A: Architectural & Timescale Comparison (4-row clean schematic)
// ============================================================================
function buildPanelASvg() {
  const W = 640, H = 430;
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <defs>
    <marker id="arrDark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#475569"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#0284c7"/>
    </marker>
    <marker id="arrRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#dc2626"/>
    </marker>
  </defs>
  <rect width="${W}" height="${H}" fill="#ffffff"/>

  <!-- Column Headers -->
  <text x="16" y="20" font-size="11.5" font-weight="700" fill="#0f172a">Control Architecture &amp; Footprint</text>
  <text x="206" y="20" font-size="11.5" font-weight="700" fill="#0f172a">Temporal Processing Pipeline</text>
  <text x="488" y="20" font-size="11.5" font-weight="700" fill="#0f172a">500 Hz Control Trade-off</text>
  <line x1="12" y1="28" x2="628" y2="28" stroke="#cbd5e1" stroke-width="1.2"/>

  <!-- ROW 1: Stateless MLP -->
  <g transform="translate(12, 38)">
    <rect x="0" y="0" width="616" height="84" rx="7" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
    <rect x="0" y="0" width="6" height="84" rx="3" fill="#64748b"/>
    <text x="14" y="22" font-size="12" font-weight="700" fill="#1e293b">1. Stateless MLP</text>
    <text x="14" y="39" font-size="10.5" fill="#475569">72.7K params · 284 KB FP32</text>
    <text x="14" y="55" font-size="10.5" fill="#475569">144.4 KFLOPs · 0.037 ms</text>
    <rect x="14" y="63" width="118" height="15" rx="3" fill="#e2e8f0"/>
    <text x="73" y="74" text-anchor="middle" font-size="9.5" font-weight="700" fill="#334155">Memoryless (0 states)</text>

    <!-- Pipeline -->
    <rect x="192" y="25" width="44" height="32" rx="5" fill="#ffffff" stroke="#64748b" stroke-width="1.3"/>
    <text x="214" y="45" text-anchor="middle" font-size="11" font-weight="700" fill="#1e293b">s<tspan baseline-shift="sub" font-size="8.5">t</tspan></text>
    <line x1="236" y1="41" x2="258" y2="41" stroke="#475569" stroke-width="1.5" marker-end="url(#arrDark)"/>
    <rect x="260" y="17" width="118" height="48" rx="6" fill="#e2e8f0" stroke="#64748b" stroke-width="1.3"/>
    <text x="319" y="37" text-anchor="middle" font-size="11" font-weight="700" fill="#1e293b">Dense 256 → 256</text>
    <text x="319" y="53" text-anchor="middle" font-size="9.8" fill="#475569">Static Algebraic Map</text>
    <line x1="378" y1="41" x2="400" y2="41" stroke="#475569" stroke-width="1.5" marker-end="url(#arrDark)"/>
    <rect x="402" y="25" width="44" height="32" rx="5" fill="#ffffff" stroke="#64748b" stroke-width="1.3"/>
    <text x="424" y="45" text-anchor="middle" font-size="11" font-weight="700" fill="#1e293b">o<tspan baseline-shift="sub" font-size="8.5">t</tspan></text>

    <!-- Trade-off -->
    <text x="466" y="27" font-size="10.2" font-weight="700" fill="#334155">No Temporal Filtering</text>
    <text x="466" y="43" font-size="9.8" fill="#475569">• Passes 15–25 mm jitter</text>
    <text x="466" y="57" font-size="9.8" fill="#475569">  straight to joint torques</text>
    <text x="466" y="72" font-size="9.8" fill="#475569">• No internal phase latch</text>
  </g>

  <!-- ROW 2: Discrete Gated RNN / LSTM -->
  <g transform="translate(12, 131)">
    <rect x="0" y="0" width="616" height="86" rx="7" fill="#faf5ff" stroke="#d8b4fe" stroke-width="1.2"/>
    <rect x="0" y="0" width="6" height="86" rx="3" fill="#7c3aed"/>
    <text x="14" y="22" font-size="12" font-weight="700" fill="#4c1d95">2. Discrete Gated LSTM</text>
    <text x="14" y="39" font-size="10.5" fill="#5b21b6">76.8K params · 300 KB FP32</text>
    <text x="14" y="55" font-size="10.5" fill="#5b21b6">151.6 KFLOPs · 0.102 ms</text>
    <rect x="14" y="63" width="132" height="15" rx="3" fill="#ede9fe"/>
    <text x="80" y="74" text-anchor="middle" font-size="9.5" font-weight="700" fill="#5b21b6">Single Discrete Step (Δt)</text>

    <!-- Pipeline -->
    <rect x="192" y="25" width="44" height="32" rx="5" fill="#ffffff" stroke="#7c3aed" stroke-width="1.3"/>
    <text x="214" y="45" text-anchor="middle" font-size="11" font-weight="700" fill="#4c1d95">s<tspan baseline-shift="sub" font-size="8.5">t</tspan></text>
    <line x1="236" y1="41" x2="258" y2="41" stroke="#475569" stroke-width="1.5" marker-end="url(#arrDark)"/>
    <rect x="260" y="14" width="118" height="44" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.3"/>
    <text x="319" y="33" text-anchor="middle" font-size="11" font-weight="700" fill="#4c1d95">4× Gate Cell (128)</text>
    <text x="319" y="48" text-anchor="middle" font-size="9.6" fill="#5b21b6">(i, f, g, o) discrete step</text>
    <!-- Recurrent self loop -->
    <path d="M 352 58 L 352 78 L 286 78 L 286 60" fill="none" stroke="#7c3aed" stroke-width="1.3" marker-end="url(#arrDark)"/>
    <text x="319" y="72" text-anchor="middle" font-size="9.0" font-weight="700" fill="#6d28d9">h<tspan baseline-shift="sub" font-size="7.2">t-1</tspan>, c<tspan baseline-shift="sub" font-size="7.2">t-1</tspan></text>
    <line x1="378" y1="41" x2="400" y2="41" stroke="#475569" stroke-width="1.5" marker-end="url(#arrDark)"/>
    <rect x="402" y="25" width="44" height="32" rx="5" fill="#ffffff" stroke="#7c3aed" stroke-width="1.3"/>
    <text x="424" y="45" text-anchor="middle" font-size="11" font-weight="700" fill="#4c1d95">o<tspan baseline-shift="sub" font-size="8.5">t</tspan></text>

    <!-- Trade-off -->
    <text x="466" y="27" font-size="10.2" font-weight="700" fill="#5b21b6">4× Gate Matrix Overhead</text>
    <text x="466" y="43" font-size="9.8" fill="#475569">• No explicit ODE time</text>
    <text x="466" y="57" font-size="9.8" fill="#475569">  constants (τ<tspan baseline-shift="sub" font-size="8">m</tspan>) or bands</text>
    <text x="466" y="72" font-size="9.8" fill="#475569">• 89×–337× larger Flash</text>
  </g>

  <!-- ROW 3: Chunked Generative Policies -->
  <g transform="translate(12, 226)">
    <rect x="0" y="0" width="616" height="88" rx="7" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.2"/>
    <rect x="0" y="0" width="6" height="88" rx="3" fill="#d97706"/>
    <text x="14" y="22" font-size="12" font-weight="700" fill="#92400e">3. Chunked Generative</text>
    <text x="14" y="38" font-size="10.2" fill="#b45309">ACT (3.12M, 12.2 MB, 4 ms)</text>
    <text x="14" y="53" font-size="10.2" fill="#b45309">Diff (1.74M, 6.8 MB, 14 ms)</text>
    <rect x="14" y="63" width="144" height="16" rx="3" fill="#fee2e2"/>
    <text x="86" y="74.5" text-anchor="middle" font-size="9.5" font-weight="700" fill="#b91c1c">4–14 ms Real CPU Lag!</text>

    <!-- Pipeline -->
    <rect x="192" y="24" width="46" height="34" rx="5" fill="#ffffff" stroke="#d97706" stroke-width="1.3"/>
    <text x="215" y="40" text-anchor="middle" font-size="10.2" font-weight="700" fill="#92400e">Hist L</text>
    <text x="215" y="52" text-anchor="middle" font-size="8.8" fill="#b45309">(4–8)</text>
    <line x1="238" y1="41" x2="256" y2="41" stroke="#475569" stroke-width="1.5" marker-end="url(#arrDark)"/>
    <rect x="258" y="15" width="114" height="50" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1.3"/>
    <text x="315" y="34" text-anchor="middle" font-size="10.5" font-weight="700" fill="#92400e">Transformer /</text>
    <text x="315" y="48" text-anchor="middle" font-size="10.2" font-weight="700" fill="#92400e">10-step DDIM</text>
    <text x="315" y="60" text-anchor="middle" font-size="8.8" fill="#dc2626">38–165 MFLOPs/q</text>
    <line x1="372" y1="41" x2="392" y2="41" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="3,2" marker-end="url(#arrRed)"/>
    <rect x="394" y="20" width="58" height="42" rx="5" fill="#ffffff" stroke="#dc2626" stroke-width="1.3"/>
    <text x="423" y="38" text-anchor="middle" font-size="10" font-weight="700" fill="#b91c1c">Chunk</text>
    <text x="423" y="52" text-anchor="middle" font-size="9.5" fill="#b91c1c">H = 16</text>

    <!-- Trade-off -->
    <text x="466" y="25" font-size="10.2" font-weight="700" fill="#b91c1c">Latency Compresses</text>
    <text x="466" y="39" font-size="10.2" font-weight="700" fill="#b91c1c">~55 ms Catch Window</text>
    <text x="466" y="55" font-size="9.8" fill="#475569">• Open-loop chunk replay</text>
    <text x="466" y="70" font-size="9.8" fill="#475569">• −7 to −10 pp on dynamic</text>
    <text x="466" y="82" font-size="9.8" fill="#475569">  Task 1 under 14 ms lag</text>
  </g>

  <!-- ROW 4: Digital DNA (Proposed) -->
  <g transform="translate(12, 323)">
    <rect x="0" y="0" width="616" height="96" rx="7" fill="#f0f9ff" stroke="#0284c7" stroke-width="1.8"/>
    <rect x="0" y="0" width="7" height="96" rx="3" fill="#0284c7"/>
    <text x="15" y="22" font-size="12.2" font-weight="700" fill="#0369a1">4. Digital DNA (Proposed)</text>
    <text x="15" y="39" font-size="10.5" font-weight="700" fill="#0284c7">728 params · 912 B W8A32</text>
    <text x="15" y="55" font-size="10.5" fill="#0369a1">1.54 KFLOPs · 0.58–0.70 µs</text>
    <rect x="15" y="65" width="150" height="19" rx="4" fill="#0284c7"/>
    <text x="90" y="78" text-anchor="middle" font-size="9.6" font-weight="700" fill="#ffffff">Bare-Metal MCU (&lt; 1 KB!)</text>

    <!-- Pipeline -->
    <rect x="192" y="29" width="42" height="34" rx="5" fill="#ffffff" stroke="#0284c7" stroke-width="1.5"/>
    <text x="213" y="50" text-anchor="middle" font-size="11" font-weight="700" fill="#0369a1">s<tspan baseline-shift="sub" font-size="8.5">t</tspan></text>
    <line x1="234" y1="46" x2="252" y2="46" stroke="#0284c7" stroke-width="1.6" marker-end="url(#arrBlue)"/>

    <!-- 3-Timescale Box -->
    <rect x="254" y="10" width="134" height="76" rx="6" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.5"/>
    <text x="321" y="24" text-anchor="middle" font-size="9.8" font-weight="700" fill="#0369a1">3-Timescale ODE Core</text>
    <rect x="261" y="29" width="120" height="15" rx="3" fill="#0ea5e9"/>
    <text x="321" y="40" text-anchor="middle" font-size="8.8" font-weight="700" fill="#ffffff">Fast Reflex: τ = 2 ms</text>
    <rect x="261" y="47" width="120" height="15" rx="3" fill="#0284c7"/>
    <text x="321" y="58" text-anchor="middle" font-size="8.8" font-weight="700" fill="#ffffff">Low-Pass: 12–50 ms</text>
    <rect x="261" y="65" width="120" height="15" rx="3" fill="#0369a1"/>
    <text x="321" y="76" text-anchor="middle" font-size="8.8" font-weight="700" fill="#ffffff">Latch h: 330–500 ms</text>

    <line x1="388" y1="46" x2="404" y2="46" stroke="#0284c7" stroke-width="1.6" marker-end="url(#arrBlue)"/>
    <rect x="406" y="22" width="48" height="48" rx="5" fill="#ffffff" stroke="#0284c7" stroke-width="1.5"/>
    <text x="430" y="42" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0369a1">21-DoF</text>
    <text x="430" y="56" text-anchor="middle" font-size="9.5" fill="#0284c7">Synergy</text>

    <!-- Trade-off -->
    <text x="466" y="24" font-size="10.4" font-weight="700" fill="#0369a1">Sub-µs Pareto Optimal</text>
    <text x="466" y="40" font-size="9.8" fill="#0f172a">• 95–100% heavy parity</text>
    <text x="466" y="55" font-size="9.8" fill="#0f172a">• 84×–3,680× INT8 smaller</text>
    <text x="466" y="70" font-size="9.8" fill="#0f172a">• 94×–6,714× fewer FLOPs</text>
    <text x="466" y="85" font-size="9.8" fill="#0f172a">• 1–10 Hz modular genes</text>
  </g>
</svg>`;
}

// ============================================================================
// Panel B: Internal Dual-Timescale Circuit & Modular Gene Expression Diagram
// ============================================================================
function buildPanelBSvg() {
  const W = 640, H = 430;
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <defs>
    <marker id="bArrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#0284c7"/>
    </marker>
    <marker id="bArrPurp" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#7c3aed"/>
    </marker>
    <marker id="bArrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#0f766e"/>
    </marker>
    <marker id="bArrAmb" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#b45309"/>
    </marker>
  </defs>
  <rect width="${W}" height="${H}" fill="#ffffff"/>

  <!-- TOP LAYER: 1-10 Hz High-Level Coordinator & Modular Flash ROM Gene Bank -->
  <rect x="14" y="10" width="612" height="84" rx="8" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.5"/>
  <text x="26" y="28" font-size="11.2" font-weight="700" fill="#92400e">Tier 1 · High-Level Coordinator (1–10 Hz) &amp; Modular Flash ROM Gene Bank (2,736 B Total W8A32)</text>

  <!-- Coordinator Box -->
  <rect x="26" y="37" width="166" height="46" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1.3"/>
  <text x="109" y="55" text-anchor="middle" font-size="10.5" font-weight="700" fill="#92400e">Semantic / Clutter</text>
  <text x="109" y="70" text-anchor="middle" font-size="10" fill="#b45309">Coordinator (1–10 Hz)</text>

  <line x1="192" y1="60" x2="218" y2="60" stroke="#b45309" stroke-width="1.7" marker-end="url(#bArrAmb)"/>

  <!-- 3 Modular Skill Genes -->
  <rect x="220" y="37" width="122" height="46" rx="6" fill="#ffffff" stroke="#0284c7" stroke-width="1.5"/>
  <text x="281" y="55" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0369a1">Gene 1: Catch</text>
  <text x="281" y="71" text-anchor="middle" font-size="9.8" fill="#0284c7">912 B W8A32 ROM</text>

  <rect x="352" y="37" width="126" height="46" rx="6" fill="#ffffff" stroke="#0f766e" stroke-width="1.5"/>
  <text x="415" y="55" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f766e">Gene 2: Sort-B</text>
  <text x="415" y="71" text-anchor="middle" font-size="9.8" fill="#0f766e">912 B W8A32 ROM</text>

  <rect x="488" y="37" width="126" height="46" rx="6" fill="#ffffff" stroke="#b45309" stroke-width="1.5"/>
  <text x="551" y="55" text-anchor="middle" font-size="10.5" font-weight="700" fill="#b45309">Gene 3: Clear-C</text>
  <text x="551" y="71" text-anchor="middle" font-size="9.8" fill="#b45309">912 B W8A32 ROM</text>

  <!-- Gene expression arrow down into Tier 2 Kernel -->
  <line x1="320" y1="94" x2="320" y2="122" stroke="#b45309" stroke-width="2.0" stroke-dasharray="4,2" marker-end="url(#bArrAmb)"/>
  <text x="328" y="112" font-size="9.8" font-weight="700" fill="#92400e">Hot-swap 912 B weight pointer (zero malloc, 96 B SRAM)</text>

  <!-- TIER 2 CONTAINER: 500 Hz Real-Time Dual-Timescale Neural Core -->
  <rect x="14" y="124" width="612" height="296" rx="9" fill="#f8fafc" stroke="#0284c7" stroke-width="1.6"/>
  <text x="26" y="143" font-size="11.2" font-weight="700" fill="#0369a1">Tier 2 · 500 Hz Dual-Timescale Continuous-Time Neural Core (728 Active Params · 1,536 FLOPs/step)</text>

  <!-- INPUT: s_t (18D) -->
  <rect x="24" y="182" width="102" height="114" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
  <text x="75" y="203" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Input s<tspan baseline-shift="sub" font-size="9">t</tspan></text>
  <text x="75" y="220" text-anchor="middle" font-size="10" font-weight="700" fill="#0284c7">(18D Egocentric)</text>
  <line x1="34" y1="228" x2="116" y2="228" stroke="#e2e8f0" stroke-width="1"/>
  <text x="75" y="244" text-anchor="middle" font-size="9.2" fill="#475569">• Relative pos/vel</text>
  <text x="75" y="259" text-anchor="middle" font-size="9.2" fill="#475569">• Lee's τ looming</text>
  <text x="75" y="274" text-anchor="middle" font-size="9.2" fill="#475569">• 5-finger tactile</text>
  <text x="75" y="289" text-anchor="middle" font-size="9.2" fill="#475569">• Proprioception</text>

  <!-- Arrow s_t -> Soma (W_phys) -->
  <line x1="126" y1="215" x2="176" y2="205" stroke="#0284c7" stroke-width="1.8" marker-end="url(#bArrBlue)"/>
  <line x1="126" y1="245" x2="176" y2="255" stroke="#0284c7" stroke-width="1.8" marker-end="url(#bArrBlue)"/>
  <rect x="130" y="221" width="44" height="17" rx="3" fill="#e0f2fe"/>
  <text x="152" y="233" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0369a1">W<tspan baseline-shift="sub" font-size="7.5">phys</tspan></text>

  <!-- SOMATIC COMPARTMENT v_t (16 neurons, partitioned into 2 bands) -->
  <rect x="180" y="156" width="268" height="136" rx="8" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.5"/>
  <text x="314" y="173" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0369a1">Somatic Membrane Compartment v<tspan baseline-shift="sub" font-size="8.5">t</tspan> ∈ ℝ<tspan baseline-shift="super" font-size="8">16</tspan></text>

  <!-- Fast Reflex Band -->
  <rect x="190" y="180" width="248" height="48" rx="6" fill="#ffffff" stroke="#0ea5e9" stroke-width="1.5"/>
  <rect x="190" y="180" width="6" height="48" rx="2" fill="#0ea5e9"/>
  <text x="203" y="197" font-size="10.4" font-weight="700" fill="#0284c7">Fast Reflex Band (v<tspan baseline-shift="sub" font-size="8">1:8</tspan>, τ<tspan baseline-shift="sub" font-size="8">m</tspan> = 2 ms = dt)</text>
  <text x="203" y="212" font-size="9.4" fill="#334155">Deadbeat v[n+1] = tanh(z[n]) · Zero-lag impact</text>
  <text x="203" y="224" font-size="9.2" fill="#0369a1">Crisp 5-finger ballistic closure inside ~55 ms</text>

  <!-- Medium Low-Pass Band -->
  <rect x="190" y="236" width="248" height="48" rx="6" fill="#ffffff" stroke="#0369a1" stroke-width="1.5"/>
  <rect x="190" y="236" width="6" height="48" rx="2" fill="#0369a1"/>
  <text x="202" y="253" font-size="9.6" font-weight="700" fill="#0369a1">Medium Low-Pass (v<tspan baseline-shift="sub" font-size="7.6">9:16</tspan>, τ<tspan baseline-shift="sub" font-size="7.6">m</tspan> ∈ [12, 50] ms)</text>
  <text x="202" y="268" font-size="9.2" fill="#334155">1st-order ODE (dt/τ<tspan baseline-shift="sub" font-size="7.6">m</tspan> ∈ [0.04, 0.167]) filter</text>
  <text x="202" y="280" font-size="9.0" fill="#0369a1">Damps 15–25 mm jitter · Saves 4.5–9.6% E</text>

  <!-- BIDIRECTIONAL CLOSED-LOOP PATHWAY: W_elig (v -> h) and W_mem (h -> v) -->
  <!-- Down arrow: W_elig -->
  <line x1="256" y1="292" x2="256" y2="334" stroke="#7c3aed" stroke-width="2.0" marker-end="url(#bArrPurp)"/>
  <rect x="186" y="302" width="64" height="22" rx="4" fill="#f3e8ff" stroke="#c4b5fd" stroke-width="1"/>
  <text x="218" y="317" text-anchor="middle" font-size="9.8" font-weight="700" fill="#6d28d9">W<tspan baseline-shift="sub" font-size="7.5">elig</tspan> (v→h)</text>

  <!-- Up arrow: W_mem -->
  <line x1="372" y1="336" x2="372" y2="294" stroke="#7c3aed" stroke-width="2.0" marker-end="url(#bArrPurp)"/>
  <rect x="378" y="302" width="66" height="22" rx="4" fill="#f3e8ff" stroke="#c4b5fd" stroke-width="1"/>
  <text x="411" y="317" text-anchor="middle" font-size="9.8" font-weight="700" fill="#6d28d9">W<tspan baseline-shift="sub" font-size="7.5">mem</tspan> (h→v)</text>

  <!-- SLOW ELIGIBILITY COMPARTMENT h_t (8D) -->
  <rect x="180" y="338" width="268" height="70" rx="8" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.6"/>
  <text x="314" y="356" text-anchor="middle" font-size="10.6" font-weight="700" fill="#5b21b6">Slow Eligibility Phase-Latch h<tspan baseline-shift="sub" font-size="8.2">t</tspan> ∈ ℝ<tspan baseline-shift="super" font-size="7.8">8</tspan></text>
  <text x="314" y="372" text-anchor="middle" font-size="8.7" fill="#4c1d95">1/α ∈ [330, 500] ms · dh/dt = −αh + β·tanh(W<tspan baseline-shift="sub" font-size="7">elig</tspan>v + c<tspan baseline-shift="sub" font-size="7">prior</tspan>)</text>
  <text x="314" y="388" text-anchor="middle" font-size="9.2" font-weight="700" fill="#6d28d9">Sustains Grasp → Lift → Transport → Release memory</text>
  <text x="314" y="401" text-anchor="middle" font-size="8.6" fill="#5b21b6">(Ablating W<tspan baseline-shift="sub" font-size="6.8">mem</tspan> or W<tspan baseline-shift="sub" font-size="6.8">elig</tspan> collapses Task 2 sorting to 0%)</text>

  <!-- c_prior badge entering h_t from left -->
  <rect x="32" y="355" width="94" height="36" rx="6" fill="#ffffff" stroke="#7c3aed" stroke-width="1.2"/>
  <text x="79" y="371" text-anchor="middle" font-size="10" font-weight="700" fill="#5b21b6">Prior Cue c<tspan baseline-shift="sub" font-size="8">prior</tspan></text>
  <text x="79" y="384" text-anchor="middle" font-size="8.8" fill="#6d28d9">(Shared constant)</text>
  <line x1="126" y1="373" x2="178" y2="373" stroke="#7c3aed" stroke-width="1.6" marker-end="url(#bArrPurp)"/>

  <!-- READOUT W_out -> o_t -> 21-DoF Body -->
  <line x1="448" y1="224" x2="486" y2="224" stroke="#0f766e" stroke-width="2.0" marker-end="url(#bArrTeal)"/>
  <rect x="451" y="200" width="34" height="17" rx="3" fill="#ccfbf1"/>
  <text x="468" y="212" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f766e">W<tspan baseline-shift="sub" font-size="7.5">out</tspan></text>

  <!-- Readout Box -->
  <rect x="488" y="176" width="128" height="94" rx="7" fill="#ffffff" stroke="#0f766e" stroke-width="1.5"/>
  <text x="552" y="196" text-anchor="middle" font-size="11" font-weight="700" fill="#0f766e">Readout o<tspan baseline-shift="sub" font-size="8.5">t</tspan> ∈ [-1,1]<tspan baseline-shift="super" font-size="8">8</tspan></text>
  <line x1="498" y1="204" x2="606" y2="204" stroke="#ccfbf1" stroke-width="1.2"/>
  <text x="552" y="220" text-anchor="middle" font-size="9.2" fill="#334155">• 3D arm residual Δp</text>
  <text x="552" y="235" text-anchor="middle" font-size="9.2" fill="#334155">• Phase blend / damp</text>
  <text x="552" y="250" text-anchor="middle" font-size="9.2" fill="#334155">• Palm pitch &amp; roll</text>
  <text x="552" y="264" text-anchor="middle" font-size="9.2" fill="#334155">• 5-finger synergy PD</text>

  <!-- Arrow o_t -> 21-DoF Body -->
  <line x1="552" y1="270" x2="552" y2="306" stroke="#0f766e" stroke-width="2.0" marker-end="url(#bArrTeal)"/>

  <rect x="488" y="308" width="128" height="100" rx="7" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.5"/>
  <text x="552" y="328" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f766e">21-DoF Embodied</text>
  <text x="552" y="343" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f766e">Phenotype Body</text>
  <line x1="498" y1="351" x2="606" y2="351" stroke="#99f6e4" stroke-width="1.2"/>
  <text x="552" y="367" text-anchor="middle" font-size="9.3" fill="#134e4a">6-DoF UR5e Impedance</text>
  <text x="552" y="381" text-anchor="middle" font-size="9.3" fill="#134e4a">+ J<tspan baseline-shift="sub" font-size="7.5">p</tspan><tspan baseline-shift="super" font-size="7.5">T</tspan>F + RNEA Gravity</text>
  <text x="552" y="397" text-anchor="middle" font-size="9.3" font-weight="700" fill="#0f766e">15-DoF 5-Finger Hand</text>
</svg>`;
}

const browser = await chromium.launch({ headless: true, channel: 'msedge' });
const page = await browser.newPage({ viewport: { width: 800, height: 600 }, deviceScaleFactor: 4 });

for (const [name, svg] of [
  ['fig_arch_compare_A', buildPanelASvg()],
  ['fig_arch_compare_B', buildPanelBSvg()]
]) {
  await page.setContent(`<!DOCTYPE html><html><body style="margin:0;padding:0;background:#fff;display:inline-block;">${svg}</body></html>`);
  const el = await page.$('svg');
  const outPng = path.join(OUT_DIR, `${name}.png`);
  await el.screenshot({ path: outPng });
  console.log(`[GENERATED] ${outPng}`);
}

await browser.close();
process.exit(0);
