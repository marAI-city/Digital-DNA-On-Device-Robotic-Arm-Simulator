import fs from 'node:fs';
import path from 'node:path';
import { spawn, type ChildProcess } from 'node:child_process';
import readline from 'node:readline';
import { defineConfig, type Plugin } from 'vite';

function findPythonExecutable(): string {
  const candidates = [
    process.env.HEAVY_POLICY_PYTHON,
    'C:\\Users\\ahlee\\.gemini\\antigravity-cli\\brain\\db925981-356b-49c6-bab2-6a5d13a2ae64\\scratch\\pt_venv\\Scripts\\python.exe',
    'python'
  ].filter(Boolean) as string[];
  for (const c of candidates) {
    if (c === 'python' || fs.existsSync(c)) return c;
  }
  return 'python';
}

function heavyPolicyBridgePlugin(): Plugin {
  let proc: ChildProcess | null = null;
  let readyPromise: Promise<string[]> | null = null;
  let loadedKeys: string[] = [];
  let pendingQueue: Array<{ resolve: (v: unknown) => void; reject: (e: Error) => void }> = [];

  const ensureBridge = (): Promise<string[]> => {
    if (readyPromise) return readyPromise;
    readyPromise = new Promise((resolve, reject) => {
      const pyExe = findPythonExecutable();
      const scriptPath = path.resolve(__dirname, 'scripts', 'heavy_policy_bridge.py');
      proc = spawn(pyExe, [scriptPath], { stdio: ['pipe', 'pipe', 'pipe'] });
      const rl = readline.createInterface({ input: proc.stdout! });

      proc.stderr?.on('data', (d) => {
        const s = String(d).trim();
        if (s) console.warn('[heavy-policy-bridge stderr]', s);
      });

      proc.on('exit', () => {
        proc = null;
        readyPromise = null;
        while (pendingQueue.length > 0) {
          pendingQueue.shift()!.reject(new Error('Heavy policy bridge exited'));
        }
      });

      rl.on('line', (line) => {
        try {
          const msg = JSON.parse(line);
          if (msg.ready) {
            loadedKeys = msg.loaded ?? [];
            resolve(loadedKeys);
            return;
          }
          const waiter = pendingQueue.shift();
          if (waiter) {
            if (msg.error) waiter.reject(new Error(msg.error));
            else waiter.resolve(msg);
          }
        } catch (err) {
          const waiter = pendingQueue.shift();
          if (waiter) waiter.reject(err as Error);
        }
      });

      proc.on('error', (err) => {
        readyPromise = null;
        reject(err);
      });
    });
    return readyPromise;
  };

  const predict = async (payload: { task: string; model: string; hist: number[][] }) => {
    await ensureBridge();
    return new Promise((resolve, reject) => {
      if (!proc || !proc.stdin) {
        reject(new Error('Bridge unavailable'));
        return;
      }
      pendingQueue.push({ resolve, reject });
      proc.stdin.write(JSON.stringify(payload) + '\n');
    });
  };

  return {
    name: 'jcde-heavy-policy-bridge',
    configureServer(server) {
      server.httpServer?.on('close', () => {
        if (proc) {
          try {
            proc.stdin?.write(JSON.stringify({ cmd: 'quit' }) + '\n');
          } catch {
            // ignore
          }
          proc.kill();
          proc = null;
        }
      });

      server.middlewares.use('/api/heavy-policy/health', async (_req, res) => {
        try {
          const loaded = await ensureBridge();
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ ok: true, loaded }));
        } catch (err) {
          res.statusCode = 503;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ ok: false, error: String(err) }));
        }
      });

      server.middlewares.use('/api/heavy-policy/predict', (req, res) => {
        if (req.method !== 'POST') {
          res.statusCode = 405;
          res.end('Method Not Allowed');
          return;
        }
        let body = '';
        req.on('data', (chunk) => {
          body += chunk;
        });
        req.on('end', async () => {
          try {
            const payload = JSON.parse(body);
            const result = await predict(payload);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify(result));
          } catch (err) {
            res.statusCode = 500;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: String(err) }));
          }
        });
      });
    }
  };
}

export default defineConfig({
  base: './',
  plugins: [heavyPolicyBridgePlugin()],
  server: {
    port: 5173,
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless'
    }
  },
  build: {
    target: 'es2022',
    outDir: 'dist',
    assetsDir: 'assets',
    chunkSizeWarningLimit: 1200
  },
  optimizeDeps: {
    exclude: ['mujoco-js']
  }
});
