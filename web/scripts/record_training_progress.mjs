/**
 * Records 3D MuJoCo WASM + Three.js training-progression videos (.webm + .png previews)
 * for each saved Digital DNA SPG-NES milestone checkpoint in `../presets/training_checkpoints/`.
 * Also refreshes `../videos/01_baseball_catch_t1_vs_t2.webm` with the final 18-DoF 4-finger hand (no disc).
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const DIST_DIR = path.resolve(process.cwd(), 'dist');
const CKPT_DIR = path.resolve(process.cwd(), '../presets/training_checkpoints');
const VIDEOS_DIR = path.resolve(process.cwd(), '../videos');
const PROG_DIR = path.join(VIDEOS_DIR, 'training_progress');
fs.mkdirSync(PROG_DIR, { recursive: true });

// Clean old progression clips before recording new run
for (const f of fs.readdirSync(PROG_DIR)) {
  if (f.endsWith('.webm') || f.endsWith('.png')) {
    fs.unlinkSync(path.join(PROG_DIR, f));
  }
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml',
  '.png': 'image/png'
};

function startStaticServer() {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = (req.url || '/').split('?')[0];
      const rel = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
      const fullPath = path.join(DIST_DIR, rel);
      if (fs.existsSync(fullPath) && fs.statSync(fullPath).isFile()) {
        const ext = path.extname(fullPath);
        res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
        fs.createReadStream(fullPath).pipe(res);
      } else {
        res.writeHead(404);
        res.end('Not Found');
      }
    });
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

async function recordCheckpoint(browser, baseUrl, ckpt, isFinal) {
  const ckptPath = path.join(CKPT_DIR, ckpt.file);
  const epTag = `ep${String(ckpt.episode).padStart(4, '0')}`;
  const outWebm = path.join(PROG_DIR, `${epTag}_baseball_hand_catch.webm`);
  const outPng = path.join(PROG_DIR, `${epTag}_baseball_hand_catch_preview.png`);

  const context = await browser.newContext({ viewport: { width: 1360, height: 820 } });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });

  await page.goto(baseUrl, { waitUntil: 'networkidle' });
  await page.waitForFunction(
    () => document.querySelector('#status-pill')?.textContent?.includes('500 Hz WASM Ready'),
    { timeout: 25000 }
  );

  // Switch to close-up view so the 4-finger dexterous hand & ball grasp are clearly visible
  await page.click('[data-cam="closeup"]');
  await page.waitForTimeout(200);

  // Load the milestone Digital DNA genome JSON via built-in dropzone input
  await page.setInputFiles('#dna-file-input', ckptPath);
  await page.waitForFunction(
    (expectedId) => document.querySelector('#dna-upload-status')?.textContent?.includes(expectedId),
    `ep${ckpt.episode}`,
    { timeout: 10000 }
  );

  // Stamp clear training milestone HUD overlay on recorded video frames
  const isGrabbed = Boolean(ckpt.grabbedPrimary && ckpt.controlRollHeld);
  const caughtLabel = isGrabbed
    ? `EP ${ckpt.episode} · 5-FINGER GRAB+110°ROLL (${ckpt.fingerPartsContacted}/6, ${ckpt.holdDurationS}s)`
    : ckpt.fingerPartsContacted > 0
      ? `EP ${ckpt.episode} · TOUCH ${ckpt.fingerPartsContacted}/6 (${ckpt.holdDurationS}s)`
      : `EP ${ckpt.episode} · UNTRAINED / MISS`;
  const tagColor = isGrabbed ? '#10b981' : ckpt.fingerPartsContacted > 0 ? '#f59e0b' : '#ef4444';

  await page.evaluate(
    ({ title, tag, color }) => {
      window.__videoHudOverride = { title, tag, color };
    },
    {
      title: `Digital DNA SPG-NES — Ep ${ckpt.episode} (21-DoF Human 5-Finger Hand Grab + 110° Roll)`,
      tag: caughtLabel,
      color: tagColor
    }
  );

  // Record Trial 1 -> 1-Shot Adapt -> Trial 2 live 3D simulation
  await page.click('#btn-record-demo');
  await page.waitForSelector('#video-modal-backdrop.open', { timeout: 65000 });

  const base64Webm = await page.evaluate(async () => {
    const v = document.querySelector('#recorded-video-player');
    if (!v || !v.src) throw new Error('Missing recorded video blob URL');
    const resp = await fetch(v.src);
    const buf = await resp.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let binary = '';
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
    }
    return btoa(binary);
  });

  const webmBuf = Buffer.from(base64Webm, 'base64');
  fs.writeFileSync(outWebm, webmBuf);

  // Close modal and capture clean end-of-Trial-2 3D screenshot
  await page.click('#btn-close-video-modal');
  await page.waitForTimeout(150);
  await page.screenshot({ path: outPng });

  // Also refresh main demo clip with the final converged 4-finger model!
  if (isFinal) {
    fs.writeFileSync(path.join(VIDEOS_DIR, '01_baseball_catch_t1_vs_t2.webm'), webmBuf);
    fs.copyFileSync(outPng, path.join(VIDEOS_DIR, '01_baseball_catch_t1_vs_t2_preview.png'));
  }

  await context.close();
  console.log(
    `[Milestone Video Saved] ${path.basename(outWebm)} (${(webmBuf.length / 1024).toFixed(1)} KB) | ` +
    `${caughtLabel} | E=${ckpt.energyJ}J | Errors=${errors.length}`
  );
  if (errors.length > 0) {
    console.error('Page errors:', errors);
    process.exitCode = 1;
  }
}

const logPath = path.join(CKPT_DIR, 'training_log.json');
if (!fs.existsSync(logPath)) {
  throw new Error(`Missing training_log.json at ${logPath}. Run train_spg_baseball first.`);
}
const log = JSON.parse(fs.readFileSync(logPath, 'utf8'));
const rawCheckpoints = log.checkpoints || [];
// Deduplicate identical plateau checkpoints to save recording time & disk while preserving every distinct leap
const checkpoints = [];
const seenFit = new Set();
for (const c of rawCheckpoints) {
  const key = `${c.fitness}_${c.holdDurationS}_${c.fingerPartsContacted}`;
  if (!seenFit.has(key)) {
    seenFit.add(key);
    checkpoints.push(c);
  }
}
console.log(`Recording ${checkpoints.length} distinct SPG-NES training milestone 3D videos (${checkpoints.map((c) => `Ep ${c.episode}`).join(' -> ')})...`);

const { server, port } = await startStaticServer();
const baseUrl = `http://127.0.0.1:${port}/`;

let browser;
try {
  try {
    browser = await chromium.launch({
      channel: 'msedge',
      headless: true,
      args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl']
    });
  } catch {
    browser = await chromium.launch({
      channel: 'chrome',
      headless: true,
      args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl']
    });
  }

  for (let i = 0; i < checkpoints.length; i++) {
    await recordCheckpoint(browser, baseUrl, checkpoints[i], i === checkpoints.length - 1);
  }
} finally {
  if (browser) await browser.close();
  server.close();
}
console.log('All training progression videos saved successfully!');
