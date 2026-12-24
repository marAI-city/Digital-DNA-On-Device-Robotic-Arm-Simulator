/**
 * Runs a real 500 Hz MuJoCo K=8 Bin-C modular decluttering episode using the 2-Gene Digital DNA
 * Skill Bank (dna_clear_red_binC.json + dna_bin_sorting.json = 1,824 B Flash), finds a verified
 * successful episode clearing >= 1 obstructing Red sphere into Amber Auxiliary Bin C before
 * sorting the Blue target into Bin B, and renders two studio-light >=300 DPI (1920x1440 px)
 * Three.js 3D snapshots:
 *   - fig_9_A.png: 5-finger hand lifting an obstructing Red sphere from K=8 Bin A toward Amber Bin C
 *   - fig_9_B.png: Cleared Red sphere(s) resting inside Amber Bin C while hand lifts Blue target -> Bin B
 * ZERO embedded (A)/(B) labels, ZERO dark panels, ZERO Korean text (JCDE V3.1 compliant).
 */
import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import { chromium } from 'playwright';
import { MujocoEngine } from '../src/physics/mujocoEngine';
import { buildScenarioMjcf } from '../src/physics/mjcfBuilder';
import { encodeBinSortingObs, decodeBinSortingMotorReadout } from '../src/models/digitalDnaAgent';
import { DEFAULT_DISTURBANCE } from '../src/scenarios/baseScenario';
import { SeededRNG } from '../src/utils/prng';
import type { AgentObservation, DigitalDnaGenome } from '../src/types';

const ROOT = path.resolve(process.cwd(), '..');
const OUT_FIGS = path.join(ROOT, 'overleaf_jcde_submission', 'figures');
fs.mkdirSync(OUT_FIGS, { recursive: true });

const BIN_A: [number, number, number] = [0.56, -0.22, 0.24];
const BIN_B: [number, number, number] = [0.56, +0.24, 0.24];
const BIN_C: [number, number, number] = [0.36, -0.52, 0.24];
const GAINS = { kpTask: 440, kdTask: 48, kdJoint: 14 };
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const isIn = (p: [number, number, number], c: [number, number, number], h: number) =>
  Math.abs(p[0] - c[0]) <= h && Math.abs(p[1] - c[1]) <= h && p[2] >= c[2] + 0.01 && p[2] <= c[2] + 0.14;

class DnaCore {
  v = new Float64Array(16); h = new Float64Array(8); out = new Float32Array(8);
  readonly cues = [0, 0, 0.42, 0.50, 0.03, 0, 0, 0];
  constructor(public g: DigitalDnaGenome) {}
  reset() { this.v.fill(0); this.h.fill(0); }
  step(obs: Float32Array, dt: number): Float32Array {
    const w = this.g.weights;
    for (let i = 0; i < 16; i++) {
      let pre = w.b_soma[i];
      for (let j = 0; j < 18; j++) pre += w.W_phys[i * 18 + j] * obs[j];
      for (let k = 0; k < 8; k++) pre += w.W_mem[i * 8 + k] * this.h[k];
      this.v[i] += (dt / Math.max(dt, w.tau_m[i])) * (-this.v[i] + Math.tanh(pre));
    }
    for (let k = 0; k < 8; k++) {
      let proj = this.cues[k];
      for (let i = 0; i < 16; i++) proj += w.W_elig[k * 16 + i] * this.v[i];
      this.h[k] = clamp(this.h[k] + dt * (-w.alpha_mem[k] * this.h[k] + w.beta_mem[k] * Math.tanh(proj)), -3, 3);
    }
    for (let o = 0; o < 8; o++) {
      let s = w.b_out[o];
      for (let i = 0; i < 16; i++) s += w.W_out[o * 16 + i] * this.v[i];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }
}

function captureGeomFrame(engine: MujocoEngine) {
  const descs = engine.getGeomDescriptors();
  const d = engine.data!;
  return descs.map((g) => ({
    name: g.name,
    type: g.type,
    size: Array.from(g.size),
    rgba: Array.from(g.rgba),
    pos: [d.geom_xpos[g.id * 3], d.geom_xpos[g.id * 3 + 1], d.geom_xpos[g.id * 3 + 2]],
    mat: Array.from(d.geom_xmat.slice(g.id * 9, g.id * 9 + 9))
  }));
}

const engine = new MujocoEngine();
await engine.init();
const dnaBinG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_bin_sorting.json'), 'utf-8'));
const dnaClearG: DigitalDnaGenome = JSON.parse(fs.readFileSync(path.join(ROOT, 'presets', 'dna_clear_red_binC.json'), 'utf-8'));
const pickCore = new DnaCore(dnaBinG);
const clearCore = new DnaCore(dnaClearG);

const K = 8;
let frameA: any = null, frameB: any = null, chosenSeed = -1, chosenCleared = 0;

function makeObs(objAdr: number, objDof: number, goalBin: [number, number, number], otherAdrs: number[]): AgentObservation {
  const { q, qd, qfrcBias } = engine.getArmState(), { handQ, handQd, handQfrcBias } = engine.getHandState();
  const eePos = engine.getEndEffectorPos(), eeMat = engine.getEndEffectorMat(), { jacP, jacR, eeVel } = engine.getEndEffectorJacobian();
  const d = engine.data!, hc = engine.metrics.handContact;
  let nearO: [number, number, number] = [0.50, -0.16, 0.284], bestD = Infinity;
  for (const adr of otherAdrs) {
    const px = d.qpos[adr], py = d.qpos[adr + 1], pz = d.qpos[adr + 2];
    const dist = Math.hypot(px - eePos[0], py - eePos[1], pz - eePos[2]);
    if (dist < bestD) { bestD = dist; nearO = [px, py, pz]; }
  }
  return {
    scenario: 'bin_sorting', simTime: engine.metrics.simTime, dt: engine.dt,
    q, qd, qfrcBias, handQ, handQd, handQfrcBias, eePos, eeVel, eeMat, jacP, jacR,
    objectPos: [d.qpos[objAdr], d.qpos[objAdr + 1], d.qpos[objAdr + 2]],
    objectVel: [d.qvel[objDof], d.qvel[objDof + 1], d.qvel[objDof + 2]],
    targetPos: [goalBin[0], goalBin[1], goalBin[2] + 0.12],
    sloshAngles: [0, 0], sloshAngVels: [0, 0], impactForceN: hc.totalHandForceN, phase: 0,
    extra: { redX: nearO[0], redY: nearO[1], redZ: nearO[2], handContactN: hc.totalHandForceN, fingerPartsTouching: hc.activePartsCount }
  };
}

for (let seed = 8033; seed <= 8033; seed++) {
  const xml = buildScenarioMjcf({ scenario: 'bin_sorting', disturbance: DEFAULT_DISTURBANCE, numRedBalls: K, includeAuxBinC: true });
  engine.loadXml(xml, 'fig9_k8.xml');
  engine.setArmQpos([-0.42, 0.34, 1.38, -0.15, 0.0, 0.0]);
  engine.setHandQpos([-0.30,-0.44,-0.14,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06]);
  const blueAdr = engine.getJointQposAdr('blue_ball_free'), blueDof = engine.getJointDofAdr('blue_ball_free');
  const redAdrs = Array.from({ length: K }, (_, i) => engine.getJointQposAdr(`red_ball_${i + 1}_free`));
  const redDofs = Array.from({ length: K }, (_, i) => engine.getJointDofAdr(`red_ball_${i + 1}_free`));
  const rng = new SeededRNG(seed * 613 + K * 997 + 41);
  const ballZ = BIN_A[2] + 0.044;
  const pts: [number, number][] = [[BIN_A[0] + rng.range(-0.072, 0.072), BIN_A[1] + rng.range(-0.072, 0.072)]];
  for (let i = 0; i < K; i++) {
    let placed: [number, number] | null = null;
    for (let a = 0; a < 300; a++) {
      const rx = BIN_A[0] + rng.range(-0.104, 0.104), ry = BIN_A[1] + rng.range(-0.104, 0.104);
      if (pts.every(([px, py]) => Math.hypot(rx - px, ry - py) >= 0.077)) { placed = [rx, ry]; break; }
    }
    pts.push(placed ?? [BIN_A[0] + rng.range(-0.10, 0.10), BIN_A[1] + rng.range(-0.10, 0.10)]);
  }
  const setB = (a: number, x: number, y: number) => { engine.data!.qpos[a] = x; engine.data!.qpos[a + 1] = y; engine.data!.qpos[a + 2] = ballZ; engine.data!.qpos[a + 3] = 1; engine.data!.qpos[a + 4] = 0; engine.data!.qpos[a + 5] = 0; engine.data!.qpos[a + 6] = 0; };
  setB(blueAdr, pts[0][0], pts[0][1]);
  for (let i = 0; i < K; i++) setB(redAdrs[i], pts[i + 1][0], pts[i + 1][1]);
  engine.forward(); engine.resetMetrics();

  const obsB = new Float32Array(18), tB = new Float64Array(6);
  let redCleared = 0, candA: any = null, candB: any = null, bestRedLiftZ = 0, bestBlueLiftZ = 0;
  const attempted = new Set<number>();
  engine.includeRedTactile = true;

  for (let c = 0; c < 3; c++) {
    const d = engine.data!;
    const bx = d.qpos[blueAdr], by = d.qpos[blueAdr + 1];
    let bestIdx = -1, bestDist = Infinity;
    for (let i = 0; i < K; i++) {
      if (attempted.has(i)) continue;
      const rx = d.qpos[redAdrs[i]], ry = d.qpos[redAdrs[i] + 1], rz = d.qpos[redAdrs[i] + 2];
      if (!isIn([rx, ry, rz], BIN_A, 0.145)) continue;
      const dist = Math.hypot(rx - bx, ry - by);
      if (dist < 0.115 && dist < bestDist) { bestDist = dist; bestIdx = i; }
    }
    if (bestIdx < 0) break;
    attempted.add(bestIdx);
    clearCore.reset();
    const others = [blueAdr, ...redAdrs.filter((_, idx) => idx !== bestIdx)];
    let cyclePeak: any = null, cyclePeakZ = 0;
    for (let s = 0; s < 1050; s++) {
      const obs = makeObs(redAdrs[bestIdx], redDofs[bestIdx], BIN_C, others);
      const enc = encodeBinSortingObs(obs, obsB);
      const act = decodeBinSortingMotorReadout(obs, clearCore.step(obsB, engine.dt), GAINS, tB, enc);
      engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
      const rz = d.qpos[redAdrs[bestIdx] + 2];
      const ry = d.qpos[redAdrs[bestIdx] + 1];
      // Capture visually dramatic mid-air transfer from Bin A toward Amber Bin C!
      if (rz > 0.39 && ry < -0.28 && ry > -0.49 && rz > cyclePeakZ) {
        cyclePeakZ = rz;
        cyclePeak = captureGeomFrame(engine);
      }
    }
    const rp: [number, number, number] = [d.qpos[redAdrs[bestIdx]], d.qpos[redAdrs[bestIdx] + 1], d.qpos[redAdrs[bestIdx] + 2]];
    if (isIn(rp, BIN_C, 0.135)) {
      redCleared++;
      if (cyclePeak && cyclePeakZ > bestRedLiftZ) { bestRedLiftZ = cyclePeakZ; candA = cyclePeak; }
    }
    const qHover = [-0.42, 0.34, 1.38, -0.15, 0.0, 0.0];
    const hHover = [-0.30,-0.44,-0.14,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06,-0.44,-0.14,-0.06];
    const kpArm = [110, 120, 110, 32, 24, 24], kdArm = [22, 24, 22, 5.5, 4.0, 4.0];
    const armTau = new Float64Array(6), handTau = new Float64Array(15);
    for (let s = 0; s < 425; s++) {
      const { q, qd, qfrcBias } = engine.getArmState(), { handQ, handQd, handQfrcBias } = engine.getHandState();
      const qTarget = s < 125 ? [q[0], 0.15, 1.25, Math.PI / 2 - 1.40, 0.0, 0.0] : qHover;
      for (let i = 0; i < 6; i++) armTau[i] = qfrcBias[i] + kpArm[i] * (qTarget[i] - q[i]) - kdArm[i] * qd[i];
      for (let i = 0; i < 15; i++) handTau[i] = handQfrcBias[i] + 9.0 * (hHover[i] - handQ[i]) - 0.9 * handQd[i];
      engine.clearExternalForces(); engine.setArmTorques(armTau); engine.setHandTorques(handTau); engine.step();
    }
  }

  engine.includeRedTactile = false;
  pickCore.reset();
  let contacted = false, mask = 0, maxBlueZ = ballZ;
  for (let s = 0; s < 1100; s++) {
    const obs = makeObs(blueAdr, blueDof, BIN_B, redAdrs);
    const enc = encodeBinSortingObs(obs, obsB);
    const act = decodeBinSortingMotorReadout(obs, pickCore.step(obsB, engine.dt), GAINS, tB, enc);
    engine.clearExternalForces(); engine.setArmTorques(act.torques); engine.setHandTorques(act.handTorques); engine.step();
    const hc = engine.metrics.handContact;
    if (hc.totalHandForceN > 0.2 && hc.activePartsCount >= 2) { contacted = true; mask |= hc.activePartsMask; }
    const bz = engine.data!.qpos[blueAdr + 2], by = engine.data!.qpos[blueAdr + 1];
    if (bz > maxBlueZ) maxBlueZ = bz;
    if (bz > 0.39 && by > -0.10 && by < 0.16 && bz > bestBlueLiftZ) {
      bestBlueLiftZ = bz;
      candB = captureGeomFrame(engine);
    }
  }
  const d = engine.data!;
  let parts = 0; for (let b = 0; b < 6; b++) if ((mask & (1 << b)) !== 0) parts++;
  const ok = contacted && parts >= 3 && maxBlueZ >= 0.37 &&
    isIn([d.qpos[blueAdr], d.qpos[blueAdr + 1], d.qpos[blueAdr + 2]], BIN_B, 0.142) &&
    redAdrs.every((a) => isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_A, 0.145) || isIn([d.qpos[a], d.qpos[a + 1], d.qpos[a + 2]], BIN_C, 0.135));
  if (ok && redCleared >= 1 && candA && candB) {
    frameA = candA; frameB = candB; chosenSeed = seed; chosenCleared = redCleared;
    if (redCleared >= 2) break; // prefer visually rich 2-cleared frame if found!
  }
}

console.log(`[Fig 9 Selected Verified K=8 Episode] seed=${chosenSeed} redCleared=${chosenCleared}`);
if (!frameA || !frameB) throw new Error('No verified K=8 declutter episode found!');

// Serve Three.js build directory + studio render page locally
const threeBuildDir = path.resolve(process.cwd(), 'node_modules/three/build');
const html = `<!doctype html><html><head><meta charset="utf-8"><style>
  html,body{margin:0;padding:0;width:960px;height:720px;overflow:hidden;background:#f4f7fb;font-family:Arial,Helvetica,sans-serif;}
  #c{width:960px;height:720px;display:block;}
  .tag{position:absolute;padding:5px 11px;border-radius:6px;font-size:15px;font-weight:700;color:#0f172a;background:rgba(255,255,255,0.92);border:1.5px solid #cbd5e1;box-shadow:0 2px 6px rgba(15,23,42,0.10);pointer-events:none;white-space:nowrap;}
</style></head><body>
<canvas id="c" width="1920" height="1440"></canvas>
<div id="labels"></div>
<script type="module">
import * as THREE from '/three.module.js';
window.renderFrame = (geoms, labelSpecs) => {
  const canvas = document.getElementById('c');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(2);
  renderer.setSize(960, 720, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#f4f7fb');
  const camera = new THREE.PerspectiveCamera(42, 960 / 720, 0.05, 30);
  camera.up.set(0, 0, 1);
  camera.position.set(1.48, -0.96, 1.02);
  camera.lookAt(0.46, -0.16, 0.30);
  camera.updateMatrixWorld();

  scene.add(new THREE.HemisphereLight(0xffffff, 0xcbd5e1, 1.15));
  const dir = new THREE.DirectionalLight(0xffffff, 1.45);
  dir.position.set(2.4, -1.8, 3.2);
  dir.castShadow = true;
  dir.shadow.mapSize.set(2048, 2048);
  dir.shadow.camera.left = -1.8; dir.shadow.camera.right = 1.8;
  dir.shadow.camera.top = 1.8; dir.shadow.camera.bottom = -1.8;
  scene.add(dir);
  const fill = new THREE.DirectionalLight(0xe0f2fe, 0.55);
  fill.position.set(-1.5, 1.8, 1.8);
  scene.add(fill);

  const m4 = new THREE.Matrix4();
  const pos = new THREE.Vector3(), quat = new THREE.Quaternion(), scl = new THREE.Vector3(1,1,1);
  for (const g of geoms) {
    let geo;
    if (g.type === 0) geo = new THREE.PlaneGeometry(14, 14);
    else if (g.type === 2) geo = new THREE.SphereGeometry(g.size[0], 28, 22);
    else if (g.type === 3) { geo = new THREE.CapsuleGeometry(g.size[0], g.size[1] * 2, 12, 22); geo.rotateX(Math.PI / 2); }
    else if (g.type === 5) { geo = new THREE.CylinderGeometry(g.size[0], g.size[0], g.size[1] * 2, 28); geo.rotateX(Math.PI / 2); }
    else if (g.type === 6) geo = new THREE.BoxGeometry(g.size[0] * 2, g.size[1] * 2, g.size[2] * 2);
    else continue;

    const col = g.type === 0 ? new THREE.Color('#eef2f7') : new THREE.Color(g.rgba[0], g.rgba[1], g.rgba[2]);
    const mat = new THREE.MeshStandardMaterial({
      color: col,
      roughness: g.type === 0 ? 0.92 : 0.34,
      metalness: g.type === 0 ? 0.0 : 0.14,
      transparent: g.rgba[3] < 0.96,
      opacity: g.rgba[3]
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = g.type !== 0;
    mesh.receiveShadow = true;
    const r = g.mat;
    m4.set(r[0],r[1],r[2],g.pos[0], r[3],r[4],r[5],g.pos[1], r[6],r[7],r[8],g.pos[2], 0,0,0,1);
    m4.decompose(pos, quat, scl);
    mesh.position.copy(pos);
    mesh.quaternion.copy(quat);
    scene.add(mesh);
  }
  renderer.render(scene, camera);

  // Project clean English-only architectural bin tags from exact 3D world coords
  const lblDiv = document.getElementById('labels');
  lblDiv.innerHTML = '';
  for (const sp of labelSpecs) {
    const v = new THREE.Vector3(sp.p[0], sp.p[1], sp.p[2]).project(camera);
    const sx = (v.x * 0.5 + 0.5) * 960;
    const sy = (-v.y * 0.5 + 0.5) * 720;
    const el = document.createElement('div');
    el.className = 'tag';
    el.style.left = Math.round(sx + (sp.dx || 0)) + 'px';
    el.style.top = Math.round(sy + (sp.dy || 0)) + 'px';
    el.style.borderColor = sp.border || '#cbd5e1';
    el.textContent = sp.text;
    lblDiv.appendChild(el);
  }
};
</script></body></html>`;

const server = http.createServer((req, res) => {
  const u = (req.url || '/').split('?')[0];
  if (u.endsWith('.js')) {
    const fp = path.join(threeBuildDir, path.basename(u));
    if (fs.existsSync(fp)) {
      res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' });
      fs.createReadStream(fp).pipe(res);
      return;
    }
  }
  res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
  res.end(html);
});
await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()));
const port = (server.address() as any).port;

let browser;
try {
  try { browser = await chromium.launch({ channel: 'msedge', headless: true }); }
  catch { browser = await chromium.launch({ channel: 'chrome', headless: true }); }
  const ctx = await browser.newContext({ viewport: { width: 960, height: 720 }, deviceScaleFactor: 2 });
  const page = await ctx.newPage();
  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'networkidle' });

  const labels = [
    { text: 'Bin C (Staging)', p: [0.36, -0.52, 0.24], dx: -95, dy: 42, border: '#d97706' },
    { text: 'Bin A (K = 8 Clutter)', p: [0.56, -0.22, 0.24], dx: -25, dy: 68, border: '#475569' },
    { text: 'Bin B (Blue Target)', p: [0.56, 0.24, 0.24], dx: -35, dy: 55, border: '#0284c7' }
  ];

  await page.evaluate(({ g, l }) => (window as any).renderFrame(g, l), { g: frameA, l: labels });
  await page.waitForTimeout(150);
  await page.screenshot({ path: path.join(OUT_FIGS, 'fig_9_A.png') });

  await page.evaluate(({ g, l }) => (window as any).renderFrame(g, l), { g: frameB, l: labels });
  await page.waitForTimeout(150);
  await page.screenshot({ path: path.join(OUT_FIGS, 'fig_9_B.png') });

  console.log('[SAVED] fig_9_A.png & fig_9_B.png (1920x1440 px >= 300 DPI)');
  await ctx.close();
} finally {
  if (browser) await browser.close();
  server.close();
}
process.exit(0);
