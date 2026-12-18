import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const DIST_DIR = path.resolve(process.cwd(), 'dist');
const VIDEOS_DIR = path.resolve(process.cwd(), '../videos');
fs.mkdirSync(VIDEOS_DIR, { recursive: true });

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

async function recordScenario(browser, baseUrl, opts) {
  const { scenario, outFile, cameraPreset } = opts;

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
    await page.waitForTimeout(350);
  }
  if (cameraPreset) {
    await page.click(`[data-cam="${cameraPreset}"]`);
    await page.waitForTimeout(250);
  }

  // Click the built-in 100% client-side 3D MediaRecorder button (Trial 1 Unadapted -> Trial 2 1-Shot Adapted)
  await page.click('#btn-record-demo');
  await page.waitForSelector('#video-modal-backdrop.open', { timeout: 60000 });

  const modalMeta = await page.textContent('#video-modal-meta');
  const lastErr = await page.textContent('#stat-error');

  // Extract the recorded WebM binary directly from the in-browser <video> Blob URL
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

  const finalPath = path.join(VIDEOS_DIR, outFile);
  fs.writeFileSync(finalPath, Buffer.from(base64Webm, 'base64'));

  // Capture a clean dashboard screenshot (close modal first)
  await page.click('#btn-close-video-modal');
  await page.waitForTimeout(150);
  const shotPath = path.join(VIDEOS_DIR, outFile.replace('.webm', '_preview.png'));
  await page.screenshot({ path: shotPath });

  await context.close();

  const sizeKB = (fs.statSync(finalPath).size / 1024).toFixed(1);
  console.log(`[3D Video Saved] ${outFile} (${sizeKB} KB) | ${modalMeta} | Final T2 Err: ${lastErr} | Errors: ${errors.length}`);
  if (errors.length > 0) {
    console.error('Errors:', errors);
    process.exitCode = 1;
  }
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

  await recordScenario(browser, baseUrl, {
    scenario: 'baseball',
    outFile: '01_baseball_catch_t1_vs_t2.webm',
    cameraPreset: 'overview'
  });

  await recordScenario(browser, baseUrl, {
    scenario: 'slosh_cup',
    outFile: '02_slosh_cup_t1_vs_t2.webm',
    cameraPreset: 'closeup'
  });

  await recordScenario(browser, baseUrl, {
    scenario: 'curling',
    outFile: '03_robot_curling_t1_vs_t2.webm',
    cameraPreset: 'overview'
  });
} finally {
  if (browser) await browser.close();
  server.close();
}
