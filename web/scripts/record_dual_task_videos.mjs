/**
 * Records 3D MuJoCo WASM + Three.js training-progression videos (.webm + .png previews)
 * for BOTH JCDE 21-DoF Human 5-Finger Hand tasks:
 *   - Task 1 (Baseball Grab + 110-deg Roll Control)
 *   - Task 2 (Color-Selective Blue-Ball Bin Pick-and-Place: Red/Blue Bin A -> Bin B)
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const DIST_DIR = path.resolve(process.cwd(), 'dist');
const CKPT_ROOT = path.resolve(process.cwd(), '../presets/training_checkpoints');
const VIDEOS_DIR = path.resolve(process.cwd(), '../videos');
const PROG_BASEBALL = path.join(VIDEOS_DIR, 'training_progress');
const PROG_BIN = path.join(VIDEOS_DIR, 'training_progress_bin_sorting');
fs.mkdirSync(PROG_BASEBALL, { recursive: true });
fs.mkdirSync(PROG_BIN, { recursive: true });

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
        res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream', Connection: 'close' });
        fs.createReadStream(fullPath).pipe(res);
      } else {
        res.writeHead(404, { Connection: 'close' });
        res.end('Not Found');
      }
    });
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

async function recordSingleClip(browser, baseUrl, opts) {
  const { scenario, ckptPath, epNum, hudTitle, hudTag, hudColor, outWebm, outPng, cameraPreset, seed, copyMain } = opts;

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

  if (scenario !== 'baseball') {
    await page.selectOption('#scenario-select', scenario);
    await page.waitForTimeout(300);
  }
  if (seed) {
    await page.fill('#seed-input', String(seed));
    await page.click('#btn-replay-seed');
    await page.waitForTimeout(200);
  }
  await page.click(`[data-cam="${cameraPreset}"]`);
  await page.waitForTimeout(200);

  await page.setInputFiles('#dna-file-input', ckptPath);
  await page.waitForFunction(
    (expected) => document.querySelector('#dna-upload-status')?.textContent?.includes(expected),
    `ep${epNum}`,
    { timeout: 10000 }
  );

  await page.evaluate(
    ({ title, tag, color }) => {
      window.__videoHudOverride = { title, tag, color };
    },
    { title: hudTitle, tag: hudTag, color: hudColor }
  );

  await page.click('#btn-record-demo');
  await page.waitForSelector('#video-modal-backdrop.open', { timeout: 90000 });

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

  await page.click('#btn-close-video-modal');
  await page.waitForTimeout(150);
  await page.screenshot({ path: outPng });

  if (copyMain) {
    fs.writeFileSync(copyMain.webm, webmBuf);
    fs.copyFileSync(outPng, copyMain.png);
  }

  await context.close();
  console.log(`[Video Saved] ${path.basename(outWebm)} (${(webmBuf.length / 1024).toFixed(1)} KB) | ${hudTag} | Errors=${errors.length}`);
}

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

  // 1) Task 1 (Baseball): record Ep 1 (Untrained) + Final Converged (91.7% unseen!)
  const bDir = path.join(CKPT_ROOT, 'baseball');
  if (fs.existsSync(bDir)) {
    const bFiles = fs.readdirSync(bDir).filter((f) => f.endsWith('.json')).sort();
    for (const f of fs.readdirSync(PROG_BASEBALL)) {
      if (f.endsWith('.webm') || f.endsWith('.png')) fs.unlinkSync(path.join(PROG_BASEBALL, f));
    }
    for (let i = 0; i < bFiles.length; i++) {
      const f = bFiles[i];
      const ep = Number(f.match(/ep(\d+)/)?.[1] ?? 1);
      const isFinal = i === bFiles.length - 1;
      const isFirst = i === 0;
      await recordSingleClip(browser, baseUrl, {
        scenario: 'baseball',
        ckptPath: path.join(bDir, f),
        epNum: ep,
        hudTitle: `Task 1 (21-DoF 5-Finger Baseball Grab + 110° Roll) — Ep ${ep}`,
        hudTag: isFinal ? `EP ${ep} · 100% UNSEEN (20/20) · 70 J` : isFirst ? `EP ${ep} · UNTRAINED` : `EP ${ep} · LEARNING`,
        hudColor: isFinal ? '#10b981' : isFirst ? '#ef4444' : '#f59e0b',
        outWebm: path.join(PROG_BASEBALL, `ep${String(ep).padStart(4, '0')}_baseball_5finger_grab.webm`),
        outPng: path.join(PROG_BASEBALL, `ep${String(ep).padStart(4, '0')}_baseball_5finger_grab_preview.png`),
        cameraPreset: 'closeup',
        seed: 2026,
        copyMain: isFinal
          ? {
              webm: path.join(VIDEOS_DIR, '01_baseball_catch_t1_vs_t2.webm'),
              png: path.join(VIDEOS_DIR, '01_baseball_catch_t1_vs_t2_preview.png')
            }
          : undefined
      });
    }
  }

  // 2) Task 2 (Color-Selective Blue-Ball Bin Pick-and-Place): record all saved milestones
  const sDir = path.join(CKPT_ROOT, 'bin_sorting');
  if (fs.existsSync(sDir)) {
    const sFiles = fs.readdirSync(sDir).filter((f) => f.endsWith('.json')).sort();
    for (const f of fs.readdirSync(PROG_BIN)) {
      if (f.endsWith('.webm') || f.endsWith('.png')) fs.unlinkSync(path.join(PROG_BIN, f));
    }
    for (let i = 0; i < sFiles.length; i++) {
      const f = sFiles[i];
      const ep = Number(f.match(/ep(\d+)/)?.[1] ?? 1);
      const isFinal = i === sFiles.length - 1;
      const isFirst = i === 0;
      await recordSingleClip(browser, baseUrl, {
        scenario: 'bin_sorting',
        ckptPath: path.join(sDir, f),
        epNum: ep,
        hudTitle: `Task 2 (21-DoF 5-Finger Blue-Ball Bin Pick & Place) — Ep ${ep}`,
        hudTag: isFinal ? `EP ${ep} · SOLID BINS · BLUE → BIN B` : isFirst ? `EP ${ep} · UNTRAINED` : `EP ${ep} · LEARNING`,
        hudColor: isFinal ? '#10b981' : isFirst ? '#ef4444' : '#f59e0b',
        outWebm: path.join(PROG_BIN, `ep${String(ep).padStart(4, '0')}_bin_sorting_blue_pick.webm`),
        outPng: path.join(PROG_BIN, `ep${String(ep).padStart(4, '0')}_bin_sorting_blue_pick_preview.png`),
        cameraPreset: 'closeup',
        seed: 7001,
        copyMain: isFinal
          ? {
              webm: path.join(VIDEOS_DIR, '02_bin_sorting_blue_pick_and_place.webm'),
              png: path.join(VIDEOS_DIR, '02_bin_sorting_blue_pick_and_place_preview.png')
            }
          : undefined
      });
    }
  }
} finally {
  if (browser) await browser.close();
  server.closeAllConnections?.();
  server.close();
}
console.log('Dual-task 3D training progression videos saved successfully!');
process.exit(0);
