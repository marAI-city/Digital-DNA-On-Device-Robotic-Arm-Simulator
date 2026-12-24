/**
 * Captures clean, high-contrast studio-light >=300 DPI (1600x1200 px) 3D viewport renders
 * for Figure 2A (Task 1 ballistic catch + 110-deg roll) and Figure 2B (Task 2 selective
 * Blue-ball lift over solid bin walls) with ZERO dark side panels and ZERO Korean text.
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const DIST_DIR = path.resolve(process.cwd(), 'dist');
const OUT_FIGS = path.resolve(process.cwd(), '../overleaf_jcde_submission/figures');
const OUT_VIDS = path.resolve(process.cwd(), '../videos');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml',
  '.png': 'image/png'
};

function startServer() {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = (req.url || '/').split('?')[0];
      const rel = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
      const fullPath = path.join(DIST_DIR, rel);
      if (fs.existsSync(fullPath) && fs.statSync(fullPath).isFile()) {
        res.writeHead(200, { 'Content-Type': MIME[path.extname(fullPath)] || 'application/octet-stream', Connection: 'close' });
        fs.createReadStream(fullPath).pipe(res);
      } else {
        res.writeHead(404, { Connection: 'close' });
        res.end('Not Found');
      }
    });
    server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }));
  });
}

async function captureTask(browser, baseUrl, opts) {
  const { scenario, seed, camPreset, waitTimeTarget, outPath, previewCopy } = opts;
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, deviceScaleFactor: 2 });
  const page = await ctx.newPage();
  await page.goto(`${baseUrl}/?theme=light`, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => document.querySelector('#status-pill')?.textContent?.includes('500 Hz WASM Ready'), { timeout: 25000 });

  // Hide ALL UI chrome so the 3D viewport expands cleanly full-bleed with zero sidebars/HUD/Korean text
  await page.addStyleTag({
    content: `
      header.topbar, aside.col, .viewport-hud-tl, .viewport-hud-tr, .viewport-legend, .viewport-controls, .controls-bar, .viewport-toolbar, .chat-panel { display: none !important; }
      main.workspace { display: block !important; padding: 0 !important; margin: 0 !important; width: 100vw !important; height: 100vh !important; }
      section.col, .viewport-card, #viewport-mount { width: 100vw !important; height: 100vh !important; margin: 0 !important; padding: 0 !important; border: none !important; border-radius: 0 !important; }
    `
  });

  if (scenario !== 'baseball') {
    await page.evaluate((sc) => {
      const sel = document.querySelector('#scenario-select');
      sel.value = sc;
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    }, scenario);
    await page.waitForTimeout(350);
  }

  await page.evaluate((s) => {
    const inp = document.querySelector('#seed-input');
    inp.value = String(s);
    document.querySelector('#btn-replay-seed').click();
  }, seed);
  await page.waitForTimeout(250);

  await page.evaluate((cam) => {
    const btn = document.querySelector(`[data-cam="${cam}"]`);
    if (btn) btn.click();
  }, camPreset);

  // Trigger trial and capture at exact visual peak
  await page.evaluate(() => {
    const btn = document.querySelector('#btn-run-trial');
    if (btn) btn.click();
  });

  await page.waitForFunction(
    (targetT) => {
      const txt = document.querySelector('#hud-sim-line')?.textContent || '';
      const m = txt.match(/t\s*=\s*([\d.]+)\s*s/);
      return m ? parseFloat(m[1]) >= targetT : false;
    },
    waitTimeTarget,
    { timeout: 20000 }
  );

  // Pause simulation immediately at peak frame
  await page.evaluate(() => {
    const btn = document.querySelector('#btn-pause');
    if (btn) btn.click();
  });
  await page.waitForTimeout(200);

  // Crop cleanly around center 3D subject (960x720 CSS px @ 2x DPR = 1920x1440 px >= 300 DPI)
  await page.screenshot({ path: outPath, clip: { x: 160, y: 70, width: 960, height: 720 } });
  if (previewCopy) fs.copyFileSync(outPath, previewCopy);
  const hudText = await page.evaluate(() => ({
    sim: document.querySelector('#hud-sim-line')?.textContent?.trim(),
    metric: document.querySelector('#hud-metric-line')?.textContent?.trim()
  }));
  console.log(`[Captured 3D Studio Render] ${path.basename(outPath)} | ${hudText.sim} | ${hudText.metric}`);
  await ctx.close();
}

const { server, port } = await startServer();
const baseUrl = `http://127.0.0.1:${port}`;
let browser;
try {
  try { browser = await chromium.launch({ channel: 'msedge', headless: true }); }
  catch { browser = await chromium.launch({ channel: 'chrome', headless: true }); }

  await captureTask(browser, baseUrl, {
    scenario: 'baseball',
    seed: 5002,
    camPreset: 'overview',
    waitTimeTarget: 1.55,
    outPath: path.join(OUT_FIGS, 'fig_2_A.png'),
    previewCopy: path.join(OUT_VIDS, 'fig2a_studio_clean.png')
  });

  await captureTask(browser, baseUrl, {
    scenario: 'bin_sorting',
    seed: 8002,
    camPreset: 'overview',
    waitTimeTarget: 1.20,
    outPath: path.join(OUT_FIGS, 'fig_2_B.png'),
    previewCopy: path.join(OUT_VIDS, 'fig2b_studio_clean.png')
  });
} finally {
  if (browser) await browser.close();
  server.close();
}
process.exit(0);
