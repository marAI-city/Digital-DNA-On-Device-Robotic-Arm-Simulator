/**
 * Generates Task 1 Publication-Quality Structural Comparison Figure (300+ DPI)
 * designed for FULL-WIDTH vertically stacked JCDE single-column layout (0.96\textwidth ≈ 15.4 cm):
 *   - figures/fig_arch_compare_A.png : Architectural & Timescale Comparison (4 rows, 960x480 -> 3840x1920 px)
 *   - figures/fig_arch_compare_B.png : Internal Dual-Timescale Circuit & Modular Gene Bank (960x510 -> 3840x2040 px)
 * Print-equivalent font scale: 16 cm width / 960 SVG units -> 1 SVG px ≈ 0.47 pt -> 23–28 SVG px ≈ 11–13 pt in print!
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const ROOT = path.resolve(process.cwd(), '..');
const OUT_DIR = path.join(ROOT, 'overleaf_jcde_submission', 'figures');
fs.mkdirSync(OUT_DIR, { recursive: true });

// ============================================================================
// Panel A: Architectural & Timescale Comparison (Full-width landscape 960 x 520)
// ============================================================================
function buildPanelASvg() {
  const W = 960, H = 532;
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <defs>
    <marker id="arrDark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#475569"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#0284c7"/>
    </marker>
    <marker id="arrRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#dc2626"/>
    </marker>
  </defs>
  <rect width="${W}" height="${H}" fill="#ffffff"/>

  <!-- Column Headers -->
  <text x="20" y="25" font-size="17" font-weight="700" fill="#0f172a">Control Architecture &amp; Footprint</text>
  <text x="328" y="25" font-size="17" font-weight="700" fill="#0f172a">Temporal Processing Pipeline</text>
  <text x="708" y="25" font-size="17" font-weight="700" fill="#0f172a">500 Hz Control Trade-off</text>
  <line x1="14" y1="36" x2="946" y2="36" stroke="#cbd5e1" stroke-width="1.6"/>

  <!-- ROW 1: Stateless MLP -->
  <g transform="translate(14, 46)">
    <rect x="0" y="0" width="932" height="106" rx="9" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
    <rect x="0" y="0" width="8" height="106" rx="4" fill="#64748b"/>
    <text x="20" y="27" font-size="17.5" font-weight="700" fill="#1e293b">1. Stateless MLP</text>
    <text x="20" y="50" font-size="15" fill="#475569">72.7K params · 284 KB FP32</text>
    <text x="20" y="71" font-size="15" fill="#475569">144.4 KFLOPs · 0.037 ms</text>
    <rect x="20" y="79" width="182" height="21" rx="4" fill="#e2e8f0"/>
    <text x="111" y="94" text-anchor="middle" font-size="13.5" font-weight="700" fill="#334155">Memoryless (0 states)</text>

    <!-- Pipeline -->
    <rect x="306" y="31" width="58" height="44" rx="7" fill="#ffffff" stroke="#64748b" stroke-width="1.6"/>
    <text x="335" y="59" text-anchor="middle" font-size="16.5" font-weight="700" fill="#1e293b">s<tspan baseline-shift="sub" font-size="12">t</tspan></text>
    <line x1="364" y1="53" x2="396" y2="53" stroke="#475569" stroke-width="2" marker-end="url(#arrDark)"/>
    <rect x="400" y="21" width="176" height="64" rx="8" fill="#e2e8f0" stroke="#64748b" stroke-width="1.6"/>
    <text x="488" y="48" text-anchor="middle" font-size="16" font-weight="700" fill="#1e293b">Dense 256 → 256</text>
    <text x="488" y="71" text-anchor="middle" font-size="14" fill="#475569">Static Algebraic Map</text>
    <line x1="576" y1="53" x2="608" y2="53" stroke="#475569" stroke-width="2" marker-end="url(#arrDark)"/>
    <rect x="612" y="31" width="58" height="44" rx="7" fill="#ffffff" stroke="#64748b" stroke-width="1.6"/>
    <text x="641" y="59" text-anchor="middle" font-size="16.5" font-weight="700" fill="#1e293b">o<tspan baseline-shift="sub" font-size="12">t</tspan></text>

    <!-- Trade-off -->
    <text x="694" y="31" font-size="15.5" font-weight="700" fill="#334155">No Temporal Filtering</text>
    <text x="694" y="54" font-size="14.2" fill="#475569">• Passes 15–25 mm jitter</text>
    <text x="694" y="73" font-size="14.2" fill="#475569">  straight to joint torques</text>
    <text x="694" y="93" font-size="14.2" fill="#475569">• No internal phase latch</text>
  </g>

  <!-- ROW 2: Discrete Gated LSTM -->
  <g transform="translate(14, 162)">
    <rect x="0" y="0" width="932" height="108" rx="9" fill="#faf5ff" stroke="#d8b4fe" stroke-width="1.5"/>
    <rect x="0" y="0" width="8" height="108" rx="4" fill="#7c3aed"/>
    <text x="20" y="27" font-size="17.5" font-weight="700" fill="#4c1d95">2. Discrete Gated LSTM</text>
    <text x="20" y="50" font-size="15" fill="#5b21b6">76.8K params · 300 KB FP32</text>
    <text x="20" y="71" font-size="15" fill="#5b21b6">151.6 KFLOPs · 0.102 ms</text>
    <rect x="20" y="80" width="204" height="21" rx="4" fill="#ede9fe"/>
    <text x="122" y="95" text-anchor="middle" font-size="13.5" font-weight="700" fill="#5b21b6">Single Discrete Step (Δt)</text>

    <!-- Pipeline -->
    <rect x="306" y="31" width="58" height="44" rx="7" fill="#ffffff" stroke="#7c3aed" stroke-width="1.6"/>
    <text x="335" y="59" text-anchor="middle" font-size="16.5" font-weight="700" fill="#4c1d95">s<tspan baseline-shift="sub" font-size="12">t</tspan></text>
    <line x1="364" y1="53" x2="396" y2="53" stroke="#475569" stroke-width="2" marker-end="url(#arrDark)"/>
    <rect x="400" y="15" width="176" height="58" rx="8" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.6"/>
    <text x="488" y="40" text-anchor="middle" font-size="16" font-weight="700" fill="#4c1d95">4× Gate Cell (128)</text>
    <text x="488" y="61" text-anchor="middle" font-size="13.8" fill="#5b21b6">(i, f, g, o) discrete step</text>
    <path d="M 536 73 L 536 98 L 440 98 L 440 76" fill="none" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#arrDark)"/>
    <text x="488" y="92" text-anchor="middle" font-size="13.2" font-weight="700" fill="#6d28d9">h<tspan baseline-shift="sub" font-size="10">t−1</tspan>, c<tspan baseline-shift="sub" font-size="10">t−1</tspan></text>
    <line x1="576" y1="53" x2="608" y2="53" stroke="#475569" stroke-width="2" marker-end="url(#arrDark)"/>
    <rect x="612" y="31" width="58" height="44" rx="7" fill="#ffffff" stroke="#7c3aed" stroke-width="1.6"/>
    <text x="641" y="59" text-anchor="middle" font-size="16.5" font-weight="700" fill="#4c1d95">o<tspan baseline-shift="sub" font-size="12">t</tspan></text>

    <!-- Trade-off -->
    <text x="694" y="31" font-size="15.5" font-weight="700" fill="#5b21b6">4× Gate Matrix Overhead</text>
    <text x="694" y="54" font-size="14.2" fill="#475569">• No explicit ODE time</text>
    <text x="694" y="73" font-size="14.2" fill="#475569">  constants (τ<tspan baseline-shift="sub" font-size="11">m</tspan>) or bands</text>
    <text x="694" y="93" font-size="14.2" fill="#475569">• 89×–337× larger Flash</text>
  </g>

  <!-- ROW 3: Chunked Generative Policies -->
  <g transform="translate(14, 280)">
    <rect x="0" y="0" width="932" height="110" rx="9" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.5"/>
    <rect x="0" y="0" width="8" height="110" rx="4" fill="#d97706"/>
    <text x="20" y="27" font-size="17.5" font-weight="700" fill="#92400e">3. Chunked Generative</text>
    <text x="20" y="49" font-size="14.8" fill="#b45309">ACT (3.12M, 12.2 MB, 4 ms)</text>
    <text x="20" y="70" font-size="14.8" fill="#b45309">Diff (1.74M, 6.8 MB, 14 ms)</text>
    <rect x="20" y="79" width="212" height="22" rx="4" fill="#fee2e2"/>
    <text x="126" y="95" text-anchor="middle" font-size="13.8" font-weight="700" fill="#b91c1c">4–14 ms Real CPU Lag</text>

    <!-- Pipeline -->
    <rect x="302" y="27" width="66" height="52" rx="7" fill="#ffffff" stroke="#d97706" stroke-width="1.6"/>
    <text x="335" y="50" text-anchor="middle" font-size="15" font-weight="700" fill="#92400e">Hist L</text>
    <text x="335" y="69" text-anchor="middle" font-size="13" fill="#b45309">(4–8)</text>
    <line x1="368" y1="53" x2="394" y2="53" stroke="#475569" stroke-width="2" marker-end="url(#arrDark)"/>
    <rect x="398" y="16" width="172" height="74" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.6"/>
    <text x="484" y="42" text-anchor="middle" font-size="15.5" font-weight="700" fill="#92400e">Transformer /</text>
    <text x="484" y="62" text-anchor="middle" font-size="15.2" font-weight="700" fill="#92400e">10-step DDIM</text>
    <text x="484" y="81" text-anchor="middle" font-size="13" font-weight="700" fill="#dc2626">38–165 MFLOPs/q</text>
    <line x1="570" y1="53" x2="598" y2="53" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="4,3" marker-end="url(#arrRed)"/>
    <rect x="602" y="24" width="76" height="58" rx="7" fill="#ffffff" stroke="#dc2626" stroke-width="1.6"/>
    <text x="640" y="49" text-anchor="middle" font-size="15" font-weight="700" fill="#b91c1c">Chunk</text>
    <text x="640" y="70" text-anchor="middle" font-size="14" font-weight="700" fill="#b91c1c">H = 16</text>

    <!-- Trade-off -->
    <text x="694" y="29" font-size="15.2" font-weight="700" fill="#b91c1c">Latency Compresses</text>
    <text x="694" y="48" font-size="15.2" font-weight="700" fill="#b91c1c">~55 ms Catch Window</text>
    <text x="694" y="69" font-size="14" fill="#475569">• Open-loop chunk replay</text>
    <text x="694" y="89" font-size="14" fill="#475569">• −7 to −10 pp on T1 (14 ms)</text>
  </g>

  <!-- ROW 4: Digital DNA (Proposed) -->
  <g transform="translate(14, 400)">
    <rect x="0" y="0" width="932" height="122" rx="9" fill="#f0f9ff" stroke="#0284c7" stroke-width="2.2"/>
    <rect x="0" y="0" width="9" height="122" rx="4" fill="#0284c7"/>
    <text x="20" y="29" font-size="18" font-weight="700" fill="#0369a1">4. Digital DNA (Proposed)</text>
    <text x="20" y="52" font-size="15.2" font-weight="700" fill="#0284c7">728 params · 912 B W8A32</text>
    <text x="20" y="74" font-size="15" fill="#0369a1">1.54 KFLOPs · 0.58–0.70 µs</text>
    <rect x="20" y="85" width="222" height="25" rx="5" fill="#0284c7"/>
    <text x="131" y="102" text-anchor="middle" font-size="14" font-weight="700" fill="#ffffff">Bare-Metal MCU (&lt; 1 KB)</text>

    <!-- Pipeline -->
    <rect x="302" y="38" width="54" height="46" rx="7" fill="#ffffff" stroke="#0284c7" stroke-width="1.8"/>
    <text x="329" y="67" text-anchor="middle" font-size="16.5" font-weight="700" fill="#0369a1">s<tspan baseline-shift="sub" font-size="12">t</tspan></text>
    <line x1="356" y1="61" x2="380" y2="61" stroke="#0284c7" stroke-width="2.2" marker-end="url(#arrBlue)"/>

    <!-- 3-Timescale Box -->
    <rect x="384" y="10" width="194" height="102" rx="8" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.8"/>
    <text x="481" y="29" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0369a1">3-Timescale ODE Core</text>
    <rect x="394" y="36" width="174" height="21" rx="4" fill="#0ea5e9"/>
    <text x="481" y="51" text-anchor="middle" font-size="13.2" font-weight="700" fill="#ffffff">Fast Reflex: τ = 2 ms</text>
    <rect x="394" y="61" width="174" height="21" rx="4" fill="#0284c7"/>
    <text x="481" y="76" text-anchor="middle" font-size="13.2" font-weight="700" fill="#ffffff">Low-Pass: 12–50 ms</text>
    <rect x="394" y="86" width="174" height="21" rx="4" fill="#0369a1"/>
    <text x="481" y="101" text-anchor="middle" font-size="13.2" font-weight="700" fill="#ffffff">Latch h: 330–500 ms</text>

    <line x1="578" y1="61" x2="600" y2="61" stroke="#0284c7" stroke-width="2.2" marker-end="url(#arrBlue)"/>
    <rect x="604" y="28" width="74" height="66" rx="7" fill="#ffffff" stroke="#0284c7" stroke-width="1.8"/>
    <text x="641" y="55" text-anchor="middle" font-size="15.2" font-weight="700" fill="#0369a1">21-DoF</text>
    <text x="641" y="76" text-anchor="middle" font-size="14" font-weight="700" fill="#0284c7">Synergy</text>

    <!-- Trade-off -->
    <text x="694" y="29" font-size="15.5" font-weight="700" fill="#0369a1">Sub-µs Pareto Optimal</text>
    <text x="694" y="51" font-size="14.2" fill="#0f172a">• 95–100% heavy parity</text>
    <text x="694" y="71" font-size="14.2" fill="#0f172a">• 84×–3,680× INT8 smaller</text>
    <text x="694" y="91" font-size="14.2" fill="#0f172a">• 94×–6,714× fewer FLOPs</text>
    <text x="694" y="111" font-size="14.2" fill="#0f172a">• 1–10 Hz modular genes</text>
  </g>
</svg>`;
}

// ============================================================================
// Panel B: Internal Dual-Timescale Circuit & Modular Gene Bank (960 x 545)
// ============================================================================
function buildPanelBSvg() {
  const W = 960, H = 550;
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">
  <defs>
    <marker id="bArrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#0284c7"/>
    </marker>
    <marker id="bArrPurp" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#7c3aed"/>
    </marker>
    <marker id="bArrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#0f766e"/>
    </marker>
    <marker id="bArrAmb" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#b45309"/>
    </marker>
  </defs>
  <rect width="${W}" height="${H}" fill="#ffffff"/>

  <!-- TIER 1: 1-10 Hz High-Level Coordinator & Modular Flash ROM Gene Bank -->
  <rect x="16" y="10" width="928" height="106" rx="10" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.8"/>
  <text x="32" y="34" font-size="16.2" font-weight="700" fill="#92400e">Tier 1 · High-Level Coordinator (1–10 Hz) &amp; Modular Flash ROM Gene Bank (2,736 B Total W8A32)</text>

  <rect x="32" y="46" width="246" height="58" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.6"/>
  <text x="155" y="70" text-anchor="middle" font-size="15.5" font-weight="700" fill="#92400e">Semantic / Clutter</text>
  <text x="155" y="92" text-anchor="middle" font-size="14.5" fill="#b45309">Coordinator (1–10 Hz)</text>

  <line x1="278" y1="75" x2="314" y2="75" stroke="#b45309" stroke-width="2.2" marker-end="url(#bArrAmb)"/>

  <rect x="318" y="46" width="194" height="58" rx="8" fill="#ffffff" stroke="#0284c7" stroke-width="1.8"/>
  <text x="415" y="70" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0369a1">Gene 1: Catch</text>
  <text x="415" y="92" text-anchor="middle" font-size="14" fill="#0284c7">912 B W8A32 ROM</text>

  <rect x="526" y="46" width="194" height="58" rx="8" fill="#ffffff" stroke="#0f766e" stroke-width="1.8"/>
  <text x="623" y="70" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f766e">Gene 2: Sort-B</text>
  <text x="623" y="92" text-anchor="middle" font-size="14" fill="#0f766e">912 B W8A32 ROM</text>

  <rect x="734" y="46" width="194" height="58" rx="8" fill="#ffffff" stroke="#b45309" stroke-width="1.8"/>
  <text x="831" y="70" text-anchor="middle" font-size="15.5" font-weight="700" fill="#b45309">Gene 3: Clear-C</text>
  <text x="831" y="92" text-anchor="middle" font-size="14" fill="#b45309">912 B W8A32 ROM</text>

  <!-- Gene expression arrow -->
  <line x1="480" y1="116" x2="480" y2="152" stroke="#b45309" stroke-width="2.5" stroke-dasharray="5,3" marker-end="url(#bArrAmb)"/>
  <text x="492" y="140" font-size="14.5" font-weight="700" fill="#92400e">Hot-swap 912 B weight pointer (zero malloc, 96 B SRAM)</text>

  <!-- TIER 2 CONTAINER -->
  <rect x="16" y="156" width="928" height="382" rx="11" fill="#f8fafc" stroke="#0284c7" stroke-width="2.0"/>
  <text x="32" y="182" font-size="16.2" font-weight="700" fill="#0369a1">Tier 2 · 500 Hz Dual-Timescale Continuous-Time Neural Core (728 Active Params · 1,536 FLOPs/step)</text>

  <!-- INPUT s_t (18D) -->
  <rect x="30" y="218" width="166" height="160" rx="9" fill="#ffffff" stroke="#334155" stroke-width="1.7"/>
  <text x="113" y="246" text-anchor="middle" font-size="17" font-weight="700" fill="#0f172a">Input s<tspan baseline-shift="sub" font-size="12.5">t</tspan></text>
  <text x="113" y="269" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0284c7">(18D Egocentric)</text>
  <line x1="44" y1="281" x2="182" y2="281" stroke="#e2e8f0" stroke-width="1.3"/>
  <text x="113" y="303" text-anchor="middle" font-size="13.8" fill="#475569">• Relative pos/vel</text>
  <text x="113" y="324" text-anchor="middle" font-size="13.8" fill="#475569">• Lee's τ looming</text>
  <text x="113" y="345" text-anchor="middle" font-size="13.8" fill="#475569">• 5-finger tactile</text>
  <text x="113" y="366" text-anchor="middle" font-size="13.8" fill="#475569">• Proprioception</text>

  <!-- Arrows s_t -> Soma -->
  <line x1="196" y1="266" x2="262" y2="254" stroke="#0284c7" stroke-width="2.2" marker-end="url(#bArrBlue)"/>
  <line x1="196" y1="306" x2="262" y2="318" stroke="#0284c7" stroke-width="2.2" marker-end="url(#bArrBlue)"/>
  <rect x="200" y="274" width="60" height="24" rx="4" fill="#e0f2fe"/>
  <text x="230" y="291" text-anchor="middle" font-size="14" font-weight="700" fill="#0369a1">W<tspan baseline-shift="sub" font-size="10.5">phys</tspan></text>

  <!-- SOMATIC COMPARTMENT v_t -->
  <rect x="268" y="196" width="404" height="184" rx="10" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.8"/>
  <text x="470" y="220" text-anchor="middle" font-size="16" font-weight="700" fill="#0369a1">Somatic Membrane Compartment v<tspan baseline-shift="sub" font-size="12">t</tspan> ∈ ℝ<tspan baseline-shift="super" font-size="11.5">16</tspan></text>

  <!-- Fast Reflex Band -->
  <rect x="282" y="230" width="376" height="66" rx="8" fill="#ffffff" stroke="#0ea5e9" stroke-width="1.8"/>
  <rect x="282" y="230" width="8" height="66" rx="3" fill="#0ea5e9"/>
  <text x="300" y="252" font-size="15" font-weight="700" fill="#0284c7">Fast Reflex Band (v<tspan baseline-shift="sub" font-size="11">1:8</tspan>, τ<tspan baseline-shift="sub" font-size="11">m</tspan> = 2 ms = dt)</text>
  <text x="300" y="272" font-size="13.8" fill="#334155">Deadbeat v[n+1] = tanh(z[n]) · Zero-lag impact</text>
  <text x="300" y="289" font-size="13.5" fill="#0369a1">Crisp 5-finger ballistic closure inside ~55 ms</text>

  <!-- Medium Low-Pass Band -->
  <rect x="282" y="304" width="376" height="66" rx="8" fill="#ffffff" stroke="#0369a1" stroke-width="1.8"/>
  <rect x="282" y="304" width="8" height="66" rx="3" fill="#0369a1"/>
  <text x="300" y="326" font-size="15" font-weight="700" fill="#0369a1">Medium Low-Pass (v<tspan baseline-shift="sub" font-size="11">9:16</tspan>, τ<tspan baseline-shift="sub" font-size="11">m</tspan> ∈ [12, 50] ms)</text>
  <text x="300" y="346" font-size="13.8" fill="#334155">1st-order ODE (dt/τ<tspan baseline-shift="sub" font-size="10.5">m</tspan> ∈ [0.04, 0.167]) filter</text>
  <text x="300" y="363" font-size="13.5" fill="#0369a1">Damps 15–25 mm jitter · Saves 4.5–8.7% E under Sev. DR</text>

  <!-- BIDIRECTIONAL CLOSED-LOOP PATHWAY -->
  <line x1="382" y1="380" x2="382" y2="424" stroke="#7c3aed" stroke-width="2.5" marker-end="url(#bArrPurp)"/>
  <rect x="276" y="388" width="98" height="30" rx="5" fill="#f3e8ff" stroke="#c4b5fd" stroke-width="1.3"/>
  <text x="325" y="408" text-anchor="middle" font-size="14.5" font-weight="700" fill="#6d28d9">W<tspan baseline-shift="sub" font-size="11">elig</tspan> (v→h)</text>

  <line x1="558" y1="428" x2="558" y2="384" stroke="#7c3aed" stroke-width="2.5" marker-end="url(#bArrPurp)"/>
  <rect x="566" y="388" width="102" height="30" rx="5" fill="#f3e8ff" stroke="#c4b5fd" stroke-width="1.3"/>
  <text x="617" y="408" text-anchor="middle" font-size="14.5" font-weight="700" fill="#6d28d9">W<tspan baseline-shift="sub" font-size="11">mem</tspan> (h→v)</text>

  <!-- SLOW ELIGIBILITY COMPARTMENT h_t -->
  <rect x="268" y="430" width="404" height="96" rx="10" fill="#f5f3ff" stroke="#7c3aed" stroke-width="2.0"/>
  <text x="470" y="454" text-anchor="middle" font-size="15.8" font-weight="700" fill="#5b21b6">Slow Eligibility Phase-Latch h<tspan baseline-shift="sub" font-size="11.5">t</tspan> ∈ ℝ<tspan baseline-shift="super" font-size="11">8</tspan></text>
  <text x="470" y="476" text-anchor="middle" font-size="13.2" fill="#4c1d95">1/α ∈ [330, 500] ms · dh/dt = −αh + β·tanh(W<tspan baseline-shift="sub" font-size="10">elig</tspan>v + c<tspan baseline-shift="sub" font-size="10">prior</tspan>)</text>
  <text x="470" y="497" text-anchor="middle" font-size="13.8" font-weight="700" fill="#6d28d9">Sustains Grasp → Lift → Transport → Release memory</text>
  <text x="470" y="516" text-anchor="middle" font-size="12.8" fill="#5b21b6">(Ablating W<tspan baseline-shift="sub" font-size="9.5">mem</tspan> or W<tspan baseline-shift="sub" font-size="9.5">elig</tspan> collapses Task 2 sorting to 0–2%)</text>

  <!-- Prior Cue c_prior -->
  <rect x="38" y="450" width="158" height="56" rx="8" fill="#ffffff" stroke="#7c3aed" stroke-width="1.5"/>
  <text x="117" y="474" text-anchor="middle" font-size="15" font-weight="700" fill="#5b21b6">Prior Cue c<tspan baseline-shift="sub" font-size="11">prior</tspan></text>
  <text x="117" y="494" text-anchor="middle" font-size="13.2" fill="#6d28d9">(Shared constant)</text>
  <line x1="196" y1="478" x2="264" y2="478" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#bArrPurp)"/>

  <!-- READOUT W_out -> o_t -> 21-DoF Body -->
  <line x1="672" y1="288" x2="726" y2="288" stroke="#0f766e" stroke-width="2.5" marker-end="url(#bArrTeal)"/>
  <rect x="676" y="255" width="48" height="24" rx="4" fill="#ccfbf1"/>
  <text x="700" y="272" text-anchor="middle" font-size="14" font-weight="700" fill="#0f766e">W<tspan baseline-shift="sub" font-size="10.5">out</tspan></text>

  <!-- Readout Box -->
  <rect x="732" y="206" width="198" height="142" rx="9" fill="#ffffff" stroke="#0f766e" stroke-width="1.8"/>
  <text x="831" y="234" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">Readout o<tspan baseline-shift="sub" font-size="11.5">t</tspan> ∈ [−1,1]<tspan baseline-shift="super" font-size="11">8</tspan></text>
  <line x1="746" y1="246" x2="916" y2="246" stroke="#ccfbf1" stroke-width="1.5"/>
  <text x="831" y="270" text-anchor="middle" font-size="14" fill="#334155">• 3D arm residual Δp</text>
  <text x="831" y="292" text-anchor="middle" font-size="14" fill="#334155">• Phase blend / damp</text>
  <text x="831" y="314" text-anchor="middle" font-size="14" fill="#334155">• Palm pitch &amp; roll</text>
  <text x="831" y="336" text-anchor="middle" font-size="14" fill="#334155">• 5-finger synergy PD</text>

  <line x1="831" y1="348" x2="831" y2="394" stroke="#0f766e" stroke-width="2.5" marker-end="url(#bArrTeal)"/>

  <rect x="732" y="398" width="198" height="128" rx="9" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.8"/>
  <text x="831" y="424" text-anchor="middle" font-size="15.8" font-weight="700" fill="#0f766e">21-DoF Embodied</text>
  <text x="831" y="445" text-anchor="middle" font-size="15.8" font-weight="700" fill="#0f766e">Phenotype Body</text>
  <line x1="746" y1="456" x2="916" y2="456" stroke="#99f6e4" stroke-width="1.5"/>
  <text x="831" y="478" text-anchor="middle" font-size="13.8" fill="#134e4a">6-DoF UR5e Impedance</text>
  <text x="831" y="497" text-anchor="middle" font-size="13.8" fill="#134e4a">+ J<tspan baseline-shift="sub" font-size="10">p</tspan><tspan baseline-shift="super" font-size="10">T</tspan>F + RNEA Gravity</text>
  <text x="831" y="517" text-anchor="middle" font-size="14" font-weight="700" fill="#0f766e">15-DoF 5-Finger Hand</text>
</svg>`;
}

const browser = await chromium.launch({ headless: true, channel: 'msedge' });
const page = await browser.newPage({ viewport: { width: 1100, height: 700 }, deviceScaleFactor: 3 });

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
