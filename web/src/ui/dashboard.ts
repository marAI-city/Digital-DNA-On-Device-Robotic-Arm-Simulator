import { SimulationController } from '../sim/simulationController';
import { SceneRenderer, type CameraPreset } from '../render/sceneRenderer';
import { ExperimentVideoRecorder } from '../render/videoRecorder';
import { TelemetryCharts } from './telemetryCharts';
import { parseNaturalLanguageToNeuromod, generateNpcInquiry } from '../nlp/lightweightCodec';
import { formatCount, formatFlops, formatSizeKB } from '../models/benchmarkMetrics';
import { validateGenome } from '../presets';
import type { AgentKind, BinDeclutterMode, ModelComparisonRow, RenderTelemetryOverlay, ScenarioId, TrialMetrics } from '../types';

function downloadText(filename: string, text: string, mime: string): void {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export class DashboardApp {
  private root: HTMLElement;
  private sim = new SimulationController();
  private renderer!: SceneRenderer;
  private charts!: TelemetryCharts;
  private videoRecorder = new ExperimentVideoRecorder();
  private autoRecordTargetTrial = 0;
  private lang: 'ko' | 'en' = 'en';
  private rafId = 0;
  private tickInFlight = false;
  private fpsFrames = 0;
  private fpsLastTime = performance.now();
  private currentFps = 60;

  constructor(root: HTMLElement) {
    this.root = root;
  }

  async mount(): Promise<void> {
    this.renderShell();
    const mountEl = this.q<HTMLElement>('#viewport-mount');
    this.renderer = new SceneRenderer(mountEl);
    this.charts = new TelemetryCharts(this.q<HTMLCanvasElement>('#convergence-chart'));

    this.bindEvents();
    this.setStatus('MuJoCo WASM 로딩 중...');

    await this.sim.init({
      onScenarioRebuilt: (scenario) => {
        this.renderer.rebuildFromEngine(this.sim.engine, scenario);
        this.updateDisturbancePanel();
        this.updateQuickHintChips();
        this.updatePhysicsMonitor();
        this.updateFootprintCard();
      },
      onTrialCompleted: (metrics) => {
        this.onTrialCompleted(metrics);
      },
      onStatusChange: (status) => {
        this.setStatus(status);
      }
    });

    this.setStatus('500 Hz WASM Ready');
    this.appendChat(
      'sys',
      'Digital DNA On-Device Robotic Arm Simulator ready. Click [Run Next Trial] or [Auto-Run 5 Trials] to verify 500 Hz 21-DoF control, or enter a natural-language hint below.'
    );
    this.startLoop();
  }

  private q<T extends Element>(selector: string): T {
    const el = this.root.querySelector<T>(selector);
    if (!el) throw new Error(`Missing DOM element: ${selector}`);
    return el;
  }

  private renderShell(): void {
    this.root.innerHTML = `
      <header class="topbar">
        <div class="brand">
          <span class="brand-dot"></span>
          <h1>Digital DNA On-Device Robotic Arm + 15-DoF Human Hand Simulator</h1>
          <span class="brand-sub">21-DoF (Arm 6 + 5-Finger Human Hand 15) · JCDE Lightweighting Testbed</span>
        </div>
        <div class="topbar-badges">
          <span class="pill" style="color:#7dd3fc;border-color:rgba(56,189,248,0.45);">21 Actuators (Hand 71.4%)</span>
          <span id="status-pill" class="pill live">Initializing...</span>
          <span id="fps-pill" class="pill mono">60 FPS / 500 Hz</span>
          <a href="https://github.com/marAI-city/Digital-DNA-On-Device-Robotic-Arm-Simulator" target="_blank" rel="noreferrer" class="pill" style="text-decoration:none;color:#38bdf8;">GitHub ↗</a>
        </div>
      </header>

      <main class="workspace">
        <!-- LEFT CONTROL COLUMN -->
        <aside class="col panel-scroll">
          <section class="panel">
            <div class="panel-title"><span>1. Scenario & Task</span></div>
            <div class="field">
              <label for="scenario-select">Benchmark Scenario (21-DoF Arm + 5-Finger Human Hand)</label>
              <select id="scenario-select">
                <option value="baseball">1. Baseball Grab &amp; Roll Control (5-Finger Human Hand)</option>
                <option value="bin_sorting">2. Selective Blue-Ball Bin Pick-and-Place (Red/Blue→Bin B)</option>
              </select>
            </div>
            <div class="field">
              <label for="model-select">Control Policy Model (JCDE Paper Suite)</label>
              <select id="model-select">
                <optgroup label="Proposed (Sub-Kilobyte MCU)">
                  <option value="digital_dna">Digital DNA (728p, 912 B W8A32, 1.54 KFLOPs)</option>
                </optgroup>
                <optgroup label="Converged Heavy Baselines (DAgger / BC — Table 9 &amp; 11)">
                  <option value="heavy_mlp256">Heavy MLP-256 (DAgger, 72.7K, 284 KB, 144 KFLOPs)</option>
                  <option value="heavy_lstm128">Heavy LSTM-128 (DAgger, 76.8K, 300 KB, 152 KFLOPs)</option>
                  <option value="act_tf_0ms">ACT Transformer (DAgger, 3.12M, 12.2 MB, 0 ms Ideal)</option>
                  <option value="act_tf_cpu">ACT Transformer (DAgger, 3.12M, 12.2 MB, 4 ms CPU)</option>
                  <option value="diffusion_0ms">1D-UNet Diffusion (DAgger, 1.74M, 6.8 MB, 0 ms Ideal)</option>
                  <option value="diffusion_cpu">1D-UNet Diffusion (DAgger, 1.74M, 6.8 MB, 14 ms CPU)</option>
                </optgroup>
                <optgroup label="Classical &amp; Matched-Budget Baselines (Table 3)">
                  <option value="classical_fsm">Classical Analytical FSM (0p, 0 KB, 0.85 KFLOPs)</option>
                  <option value="standard_mlp">Standard MLP (Table 3, 5.9K, 23.0 KB, 12.3 KFLOPs)</option>
                  <option value="compact_gru">Compact GRU (Table 3, 1.22K, 4.77 KB, 3.1 KFLOPs)</option>
                  <option value="vla_delay">Cloud VLA Reference (7B, 14 GB, 50–150 ms Delay)</option>
                </optgroup>
              </select>
            </div>
            <div id="vla-delay-row" class="field" style="display:none;">
              <div class="field-row">
                <label for="vla-latency-slider">Simulated Inference Delay</label>
                <span id="vla-latency-val" class="mono">100 ms</span>
              </div>
              <input id="vla-latency-slider" type="range" min="50" max="150" step="25" value="100" />
            </div>
          </section>

          <section class="panel">
            <div class="panel-title"><span>2. Hidden Physical Disturbances</span></div>
            <div id="disturbance-controls"></div>
          </section>

          <section class="panel">
            <div class="panel-title"><span>3. Determinism & Custom DNA</span></div>
            <div class="field-row">
              <label for="seed-input">Base Seed (Per-Trial Random)</label>
              <div style="display:flex;gap:5px;">
                <input id="seed-input" type="number" value="2026" style="width:74px;" />
                <button id="btn-replay-seed" class="mini">Replay</button>
                <button id="btn-random-seed" class="mini" title="Pick a fresh random seed & run">🎲</button>
              </div>
            </div>
            <div id="dna-dropzone" class="dropzone" tabindex="0">
              Drop custom <strong>dna.json</strong> here or click to upload
              <input id="dna-file-input" type="file" accept=".json,application/json" style="display:none;" />
            </div>
            <div id="dna-upload-status" style="font-size:11px;color:#94a3b8;"></div>
          </section>
        </aside>

        <!-- CENTER 3D VIEWPORT COLUMN -->
        <section class="col">
          <div class="viewport-card">
            <div id="viewport-mount"></div>
            <div class="viewport-hud-tl">
              <div id="hud-sim-line" class="hud-chip">Trial #0 · t = 0.000 s</div>
              <div id="hud-metric-line" class="hud-chip">E_mech: 0.0 J · Peak Impact: 0.0 N</div>
              <div id="hud-spill-alert" class="hud-chip warn" style="display:none;">SPILL WARNING: |θ| > 22°</div>
            </div>
            <div class="viewport-hud-tr">
              <button class="mini active-tab" data-cam="overview">Overview</button>
              <button class="mini" data-cam="closeup">Close-up EE</button>
              <button class="mini" data-cam="side">Side View</button>
            </div>
            <div class="viewport-legend">
              <span class="legend-item"><span class="swatch pred"></span>Predicted Arc</span>
              <span class="legend-item"><span class="swatch actual"></span>Actual Trajectory</span>
            </div>
          </div>

          <div class="panel">
            <div class="transport-bar">
              <button id="btn-next-trial" class="primary">▶ Run Next Trial</button>
              <button id="btn-auto-5" class="accent-green">⏩ Auto-Run 5 Trials</button>
              <button id="btn-compare-all" class="accent-gold">📊 Paper Multi-Model Benchmark</button>
              <button id="btn-record-demo" class="rec-btn">🎬 Record T1→T2 Video</button>
              <button id="btn-manual-rec" class="mini">⏺ Rec</button>
              <button id="btn-pause">⏸ Pause</button>
              <button id="btn-reset-mem" class="danger">↺ Reset</button>
            </div>
          </div>
        </section>

        <!-- RIGHT TELEMETRY & HITL CHAT COLUMN -->
        <aside class="col panel-scroll">
          <section class="panel">
            <div class="panel-title">
              <span>Model Footprint, FLOPs & Lightweighting</span>
              <span id="adapt-badge" class="mono" style="color:#10b981;">1-Shot Ready</span>
            </div>
            <div class="footprint-grid">
              <div class="stat-box">
                <div class="stat-label">Parameters / Size</div>
                <div id="stat-params" class="stat-value cyan">761 · 6.18 KB</div>
              </div>
              <div class="stat-box">
                <div class="stat-label">Compute (FLOPs/step)</div>
                <div id="stat-flops" class="stat-value good">2.18 KFLOPs</div>
              </div>
              <div class="stat-box">
                <div class="stat-label">Inference Latency</div>
                <div id="stat-latency" class="stat-value good">0.005 ms</div>
              </div>
              <div class="stat-box">
                <div class="stat-label">Last Task Error</div>
                <div id="stat-error" class="stat-value warn">—</div>
              </div>
            </div>
            <div id="mini-savings-grid" class="mini-savings-grid"></div>
          </section>

          <section class="panel">
            <div class="panel-title"><span>Trial-by-Trial Convergence (Error vs. Energy)</span></div>
            <div class="chart-wrap">
              <canvas id="convergence-chart"></canvas>
            </div>
          </section>

          <section class="panel">
            <div class="panel-title"><span>Hidden Physics Inference (Est. vs. Truth)</span></div>
            <table class="physics-table">
              <thead>
                <tr>
                  <th>Latent Parameter</th>
                  <th>Estimated</th>
                  <th>Ground Truth</th>
                  <th>Match</th>
                </tr>
              </thead>
              <tbody id="physics-monitor-body"></tbody>
            </table>
          </section>

          <section class="panel" style="flex:1;">
            <div class="panel-title">
              <span>Active Inquiry & HITL Neuromodulation</span>
              <button id="btn-lang-toggle" class="mini">한국어 / EN</button>
            </div>
            <div id="chat-log" class="chat-box"></div>
            <div id="quick-hint-chips" class="quick-chips"></div>
            <div class="chat-input-row">
              <input id="chat-input" type="text" placeholder="자연어 힌트 입력 (예: 오른쪽으로 많이 휘어져, 부드럽게 받아)" />
              <button id="btn-send-hint" class="primary">Apply</button>
            </div>
            <div class="export-row">
              <button id="btn-export-json" class="mini">Export Log (JSON)</button>
              <button id="btn-export-csv" class="mini">Export Trials (CSV)</button>
              <button id="btn-download-dna" class="mini">Download DNA (.json)</button>
            </div>
          </section>
        </aside>
      </main>

      <!-- End-of-Experiment Lightweighting & FLOPs Comparison Modal -->
      <div id="bench-modal-backdrop" class="video-modal-backdrop">
        <div class="video-modal" style="width:min(1040px, 96vw);">
          <div class="video-modal-header">
            <strong id="bench-modal-title">⚡ End-of-Experiment Lightweighting & FLOPs Summary (21-DoF Arm + 15-DoF 5-Finger Hand)</strong>
            <button id="btn-close-bench-modal" class="mini">✕ Close</button>
          </div>
          <div id="bench-kpi-cards" class="bench-highlight-grid"></div>
          <div style="overflow-x:auto;">
            <table class="bench-table">
              <thead>
                <tr>
                  <th>Control Model (21-DoF)</th>
                  <th>Params</th>
                  <th>Model Size</th>
                  <th>FLOPs / Step</th>
                  <th>500Hz Compute</th>
                  <th>Param Lightweighting</th>
                  <th>FLOPs Reduction</th>
                  <th>T1 → T2 Error (cm)</th>
                  <th>Hand / Total E (J)</th>
                </tr>
              </thead>
              <tbody id="bench-table-body"></tbody>
            </table>
          </div>
          <div class="video-modal-actions">
            <span id="bench-modal-note" style="margin-right:auto;color:#94a3b8;font-size:11px;align-self:center;"></span>
            <button id="btn-rerun-bench" class="accent-green">↻ Re-run All Paper Models on Current Scenario</button>
            <button id="btn-close-bench-ok" class="primary">확인 (Close)</button>
          </div>
        </div>
      </div>

      <!-- Inline 3D Experiment Video Preview Modal -->
      <div id="video-modal-backdrop" class="video-modal-backdrop">
        <div class="video-modal">
          <div class="video-modal-header">
            <strong id="video-modal-title">🎬 Recorded 3D Simulation Video (MuJoCo WASM + Three.js)</strong>
            <button id="btn-close-video-modal" class="mini">✕ Close</button>
          </div>
          <video id="recorded-video-player" controls autoplay loop playsinline></video>
          <div class="video-modal-actions">
            <span id="video-modal-meta" class="mono" style="margin-right:auto;color:#94a3b8;font-size:11px;align-self:center;"></span>
            <button id="btn-download-video" class="primary">⬇ Download .webm Video</button>
          </div>
        </div>
      </div>
    `;
  }

  private bindEvents(): void {
    // Scenario selector
    this.q<HTMLSelectElement>('#scenario-select').addEventListener('change', (e) => {
      const id = (e.target as HTMLSelectElement).value as ScenarioId;
      this.sim.selectScenario(id);
      this.charts.update(this.sim.trialHistory);
      this.q('#stat-error').textContent = '—';
    });

    // Model switcher (async preload for Heavy MLP/LSTM .bin & ACT/Diffusion PyTorch bridge)
    this.q<HTMLSelectElement>('#model-select').addEventListener('change', async (e) => {
      const kind = (e.target as HTMLSelectElement).value as AgentKind;
      this.q<HTMLElement>('#vla-delay-row').style.display = kind === 'vla_delay' ? 'flex' : 'none';
      await this.sim.selectAgentAsync(kind);
      this.charts.update(this.sim.trialHistory);
      this.updateFootprintCard();
      this.updatePhysicsMonitor();
      this.q('#stat-error').textContent = '—';
      this.appendChat('sys', `Switched control policy to: ${this.sim.getAgent().name}`);
    });

    // VLA Latency slider
    this.q<HTMLInputElement>('#vla-latency-slider').addEventListener('input', (e) => {
      const ms = Number((e.target as HTMLInputElement).value);
      this.q('#vla-latency-val').textContent = `${ms} ms`;
      this.sim.setVlaLatencyMs(ms);
      this.updateFootprintCard();
    });

    // Transport buttons
    this.q('#btn-next-trial').addEventListener('click', () => {
      void this.sim.runNextTrialAsync();
    });

    this.q('#btn-auto-5').addEventListener('click', () => {
      void this.sim.autoRunTrialsAsync(5);
    });

    // Full Paper Multi-Model Comparative Lightweighting & FLOPs Benchmark Report
    const openBenchmarkModal = async (runNow = true) => {
      if (runNow) {
        this.setStatus('Running Paper Benchmark...');
        const rows = await this.sim.runPaperComparisonBenchmarkAsync((msg) => this.setStatus(msg));
        this.renderBenchmarkModal(rows);
        this.setStatus('500 Hz WASM Ready');
      } else {
        this.renderBenchmarkModal(this.sim.getPaperComparisonSummary());
      }
      this.q('#bench-modal-backdrop').classList.add('open');
      this.updateFootprintCard();
      this.updatePhysicsMonitor();
    };
    this.q('#btn-compare-all').addEventListener('click', () => void openBenchmarkModal(true));
    this.q('#btn-rerun-bench').addEventListener('click', () => void openBenchmarkModal(true));
    this.q('#btn-close-bench-modal').addEventListener('click', () => {
      this.q('#bench-modal-backdrop').classList.remove('open');
    });
    this.q('#btn-close-bench-ok').addEventListener('click', () => {
      this.q('#bench-modal-backdrop').classList.remove('open');
    });

    // One-click 3D T1 -> T2 Demo Video Recording
    this.q('#btn-record-demo').addEventListener('click', () => {
      if (this.videoRecorder.isRecording()) {
        this.autoRecordTargetTrial = 0;
        this.videoRecorder.stop();
        this.updateRecordButtonStates();
        return;
      }
      this.sim.resetMemory();
      this.charts.update([]);
      this.autoRecordTargetTrial = 2;
      const started = this.videoRecorder.start(this.renderer.renderer.domElement, (url, blob) => {
        this.openVideoModal(url, blob);
        this.updateRecordButtonStates();
      });
      if (!started) {
        this.appendChat('sys', '이 브라우저는 MediaRecorder 3D 녹화를 지원하지 않습니다.');
        return;
      }
      this.updateRecordButtonStates();
      this.appendChat('sys', '🎬 3D 실험 동영상 녹화를 시작했습니다 (Trial 1 미적응 → Trial 2 1-Shot 적응 자동 녹화)...');
      this.sim.autoRunTrials(2);
    });

    // Manual Rec / Stop toggle
    this.q('#btn-manual-rec').addEventListener('click', () => {
      if (this.videoRecorder.isRecording()) {
        this.autoRecordTargetTrial = 0;
        this.videoRecorder.stop();
        this.updateRecordButtonStates();
      } else {
        const started = this.videoRecorder.start(this.renderer.renderer.domElement, (url, blob) => {
          this.openVideoModal(url, blob);
          this.updateRecordButtonStates();
        });
        if (started) {
          this.updateRecordButtonStates();
          this.appendChat('sys', '⏺ 수동 3D 녹화 시작 — 원하시는 실험을 실행한 뒤 [⏹ Stop]을 눌러주세요.');
        }
      }
    });

    // Video modal controls
    this.q('#btn-close-video-modal').addEventListener('click', () => {
      this.q('#video-modal-backdrop').classList.remove('open');
      this.q<HTMLVideoElement>('#recorded-video-player').pause();
    });
    this.q('#btn-download-video').addEventListener('click', () => {
      const rec = this.videoRecorder.getLastRecording();
      if (!rec) return;
      const a = document.createElement('a');
      a.href = rec.url;
      a.download = `digital_dna_3d_${this.sim.activeScenarioId}_seed${this.sim.seed}.webm`;
      a.click();
    });

    this.q('#btn-pause').addEventListener('click', () => {
      const paused = this.sim.togglePause();
      this.q('#btn-pause').textContent = paused ? '▶ Resume' : '⏸ Pause';
    });

    this.q('#btn-reset-mem').addEventListener('click', () => {
      this.sim.resetMemory();
      this.charts.update(this.sim.trialHistory);
      this.updatePhysicsMonitor();
      this.updateFootprintCard();
      this.q('#stat-error').textContent = '—';
      this.appendChat('sys', this.lang === 'ko' ? 'DNA 기억을 초기 Prior 상태로 리셋했습니다.' : 'Reset Digital DNA memory to fresh priors.');
    });

    // Seed replay & random seed
    this.q('#btn-replay-seed').addEventListener('click', () => {
      const val = Number(this.q<HTMLInputElement>('#seed-input').value) || 2026;
      this.sim.seed = val;
      this.sim.resetMemory();
      this.charts.update([]);
      void this.sim.runNextTrialAsync();
    });
    this.q('#btn-random-seed').addEventListener('click', () => {
      const randSeed = Math.floor(1000 + Math.random() * 8900);
      this.q<HTMLInputElement>('#seed-input').value = String(randSeed);
      this.sim.seed = randSeed;
      this.sim.resetMemory();
      this.charts.update([]);
      void this.sim.runNextTrialAsync();
    });

    // Camera presets
    this.root.querySelectorAll<HTMLButtonElement>('[data-cam]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const preset = btn.dataset.cam as CameraPreset;
        this.root.querySelectorAll('[data-cam]').forEach((b) => b.classList.remove('active-tab'));
        btn.classList.add('active-tab');
        this.renderer.setCameraPreset(preset, this.sim.activeScenarioId);
      });
    });

    // Custom DNA drag-and-drop & file upload
    const dropzone = this.q<HTMLElement>('#dna-dropzone');
    const fileInput = this.q<HTMLInputElement>('#dna-file-input');

    dropzone.addEventListener('click', () => fileInput.click());
    dropzone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropzone.classList.add('dragover');
    });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
      const file = e.dataTransfer?.files[0];
      if (file) this.handleGenomeFile(file);
    });
    fileInput.addEventListener('change', () => {
      const file = fileInput.files?.[0];
      if (file) this.handleGenomeFile(file);
      fileInput.value = '';
    });

    // Language toggle
    this.q('#btn-lang-toggle').addEventListener('click', () => {
      this.lang = this.lang === 'ko' ? 'en' : 'ko';
      this.q<HTMLInputElement>('#chat-input').placeholder =
        this.lang === 'ko'
          ? '자연어 힌트 입력 (예: 오른쪽으로 많이 휘어져, 부드럽게 받아)'
          : 'Enter natural-language hint (e.g., Curves right a lot, soft catch)';
      this.updateQuickHintChips();
    });

    // Chat send
    const sendHint = () => {
      const input = this.q<HTMLInputElement>('#chat-input');
      const text = input.value.trim();
      if (!text) return;
      input.value = '';
      this.handleUserHint(text);
    };
    this.q('#btn-send-hint').addEventListener('click', sendHint);
    this.q<HTMLInputElement>('#chat-input').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') sendHint();
    });

    // Exports
    this.q('#btn-export-json').addEventListener('click', () => {
      downloadText(
        `digital_dna_log_${this.sim.activeScenarioId}_seed${this.sim.seed}.json`,
        this.sim.exportExperimentLogJson(),
        'application/json'
      );
    });
    this.q('#btn-export-csv').addEventListener('click', () => {
      downloadText(
        `digital_dna_trials_${this.sim.activeScenarioId}_seed${this.sim.seed}.csv`,
        this.sim.exportTrialsCsv(),
        'text/csv'
      );
    });
    this.q('#btn-download-dna').addEventListener('click', () => {
      const genome = this.sim.getAgent().exportGenome();
      if (!genome) {
        this.appendChat('sys', '현재 선택된 모델(Baseline/VLA)은 DNA JSON 내보내기를 지원하지 않습니다. Digital DNA 모델을 선택해 주세요.');
        return;
      }
      downloadText(
        `${genome.genomeId}_adapted.json`,
        JSON.stringify(genome, null, 2),
        'application/json'
      );
    });
  }

  private async handleGenomeFile(file: File): Promise<void> {
    const statusEl = this.q<HTMLElement>('#dna-upload-status');
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const check = validateGenome(parsed);
      if (!check.valid || !check.genome) {
        statusEl.style.color = '#f87171';
        statusEl.textContent = `Schema error: ${check.error}`;
        return;
      }
      this.sim.loadCustomGenome(check.genome);
      this.q<HTMLSelectElement>('#model-select').value = 'digital_dna';
      this.q<HTMLElement>('#vla-delay-row').style.display = 'none';
      this.charts.update([]);
      this.updateFootprintCard();
      this.updatePhysicsMonitor();
      statusEl.style.color = '#34d399';
      statusEl.textContent = `Loaded "${check.genome.genomeId}" (${(file.size / 1024).toFixed(2)} KB)`;
      this.appendChat('sys', `커스텀 Digital DNA (${check.genome.genomeId}) 로드 완료!`);
    } catch (err) {
      statusEl.style.color = '#f87171';
      statusEl.textContent = `Invalid JSON file: ${String(err)}`;
    }
  }

  private handleUserHint(text: string): void {
    const signal = parseNaturalLanguageToNeuromod(text, this.sim.activeScenarioId);
    this.sim.applyUserFeedback(signal);
    this.appendChat('user', text, signal.summaryBadges);
    this.updatePhysicsMonitor();
    this.updateFootprintCard();
  }

  private updateDisturbancePanel(): void {
    const container = this.q<HTMLElement>('#disturbance-controls');
    const sc = this.sim.activeScenarioId;
    const d = this.sim.disturbance;

    if (sc === 'baseball') {
      container.innerHTML = `
        <div class="field">
          <div class="field-row"><label>Lateral Magnus Spin (a_spin)</label><span id="val-spin" class="mono">${d.spinAccelY.toFixed(1)} m/s²</span></div>
          <input id="sl-spin" type="range" min="-4.2" max="4.2" step="0.2" value="${d.spinAccelY}" />
        </div>
        <div class="field">
          <div class="field-row"><label>Crosswind Drag</label><span id="val-drag" class="mono">${d.windDrag.toFixed(2)}</span></div>
          <input id="sl-drag" type="range" min="0" max="0.30" step="0.02" value="${d.windDrag}" />
        </div>
        <div class="field">
          <div class="field-row"><label>Ball Restitution</label><span id="val-rest" class="mono">${d.ballRestitution.toFixed(2)}</span></div>
          <input id="sl-rest" type="range" min="0.35" max="0.95" step="0.05" value="${d.ballRestitution}" />
        </div>
        <div class="field">
          <div class="field-row"><label>Upstream Vision Noise (σ)</label><span id="val-vnoise" class="mono">${this.sim.perceptionNoiseMm} mm</span></div>
          <input id="sl-vnoise" type="range" min="0" max="15" step="5" value="${this.sim.perceptionNoiseMm}" />
        </div>
      `;
      this.q<HTMLInputElement>('#sl-spin').addEventListener('input', (e) => {
        const v = Number((e.target as HTMLInputElement).value);
        this.q('#val-spin').textContent = `${v.toFixed(1)} m/s²`;
        this.sim.setDisturbance({ spinAccelY: v });
      });
      this.q<HTMLInputElement>('#sl-drag').addEventListener('input', (e) => {
        const v = Number((e.target as HTMLInputElement).value);
        this.q('#val-drag').textContent = v.toFixed(2);
        this.sim.setDisturbance({ windDrag: v });
      });
      this.q<HTMLInputElement>('#sl-rest').addEventListener('input', (e) => {
        const v = Number((e.target as HTMLInputElement).value);
        this.q('#val-rest').textContent = v.toFixed(2);
        this.sim.setDisturbance({ ballRestitution: v });
      });
      this.q<HTMLInputElement>('#sl-vnoise').addEventListener('input', (e) => {
        const v = Number((e.target as HTMLInputElement).value);
        this.q('#val-vnoise').textContent = `${v} mm`;
        this.sim.setPerceptionNoiseMm(v);
        this.updatePhysicsMonitor();
      });
    } else if (sc === 'bin_sorting') {
      const binSc = this.sim.getBinScenario();
      const K = binSc.numRedBalls;
      const mode = binSc.declutterMode;
      container.innerHTML = `
        <div class="field">
          <div class="field-row">
            <label>Red Distractor Balls (K)</label>
            <span id="val-red-k" class="mono" style="color:#f87171;">K = ${K} (${K + 1} total)</span>
          </div>
          <input id="sl-red-k" type="range" min="1" max="10" step="1" value="${K}" />
          <div class="preset-row" style="margin-top:4px;">
            ${[2, 4, 6, 8, 10]
              .map(
                (v) =>
                  `<button class="mini ${K === v ? 'active-tab' : ''}" data-red-k="${v}">K=${v}</button>`
              )
              .join('')}
          </div>
        </div>
        <div class="field" style="margin-top:8px;">
          <div class="field-row">
            <label>Decluttering Strategy</label>
            <span class="mono" style="color:#38bdf8;">${mode === 'single_shot' ? 'Single-Shot' : mode === 'singulation_1skill' ? '1-Skill' : '2-Skill Bin C'}</span>
          </div>
          <div class="preset-row" style="margin-top:4px;">
            <button class="mini ${mode === 'single_shot' ? 'active-tab' : ''}" data-dmode="single_shot">Single-Shot</button>
            <button class="mini ${mode === 'singulation_1skill' ? 'active-tab' : ''}" data-dmode="singulation_1skill">1-Skill Singul.</button>
            <button class="mini ${mode === 'binC_2skill' ? 'active-tab' : ''}" data-dmode="binC_2skill">2-Skill Bin C</button>
          </div>
          <div style="font-size:10.5px;color:#94a3b8;line-height:1.35;margin-top:4px;">
            1 BLUE target + K RED distractors in Bin A. 2-Skill Bin C adds Amber Staging Bin C for human-like interactive clearing.
          </div>
        </div>
        <div class="preset-row" style="margin-top:6px;">
          <button class="mini" data-vnoise="0">0 mm</button>
          <button class="mini" data-vnoise="5">5 mm</button>
          <button class="mini" data-vnoise="10">10 mm</button>
          <button class="mini" data-vnoise="15">15 mm</button>
        </div>
        <div class="field" style="margin-top:6px;">
          <div class="field-row"><label>Upstream Vision Noise (σ)</label><span id="val-vnoise-bin" class="mono">${this.sim.perceptionNoiseMm} mm</span></div>
          <input id="sl-vnoise-bin" type="range" min="0" max="20" step="5" value="${this.sim.perceptionNoiseMm}" />
        </div>
      `;

      const applyK = (nextK: number) => {
        this.sim.setBinConfig({ numRedBalls: nextK });
        this.charts.update([]);
      };
      this.q<HTMLInputElement>('#sl-red-k').addEventListener('change', (e) => {
        applyK(Number((e.target as HTMLInputElement).value));
      });
      this.q<HTMLInputElement>('#sl-red-k').addEventListener('input', (e) => {
        const v = Number((e.target as HTMLInputElement).value);
        this.q('#val-red-k').textContent = `K = ${v} (${v + 1} total)`;
      });
      container.querySelectorAll<HTMLButtonElement>('[data-red-k]').forEach((btn) => {
        btn.addEventListener('click', () => applyK(Number(btn.dataset.redK)));
      });
      container.querySelectorAll<HTMLButtonElement>('[data-dmode]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const nextMode = btn.dataset.dmode as BinDeclutterMode;
          this.sim.setBinConfig({ declutterMode: nextMode });
          this.charts.update([]);
        });
      });
      container.querySelectorAll<HTMLButtonElement>('[data-vnoise]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const v = Number(btn.dataset.vnoise);
          this.q<HTMLInputElement>('#sl-vnoise-bin').value = String(v);
          this.q('#val-vnoise-bin').textContent = `${v} mm`;
          this.sim.setPerceptionNoiseMm(v);
          this.updatePhysicsMonitor();
        });
      });
      this.q<HTMLInputElement>('#sl-vnoise-bin').addEventListener('input', (e) => {
        const v = Number((e.target as HTMLInputElement).value);
        this.q('#val-vnoise-bin').textContent = `${v} mm`;
        this.sim.setPerceptionNoiseMm(v);
        this.updatePhysicsMonitor();
      });
    } else if (sc === 'slosh_cup') {
      container.innerHTML = `
        <div class="field">
          <div class="field-row"><label>Unknown Payload Mass Multiplier</label><span id="val-mass" class="mono">${d.payloadMultiplier.toFixed(1)}x (${(0.45 * d.payloadMultiplier).toFixed(2)} kg)</span></div>
          <input id="sl-mass" type="range" min="1.0" max="4.0" step="0.2" value="${d.payloadMultiplier}" />
        </div>
        <div class="field">
          <div class="field-row"><label>Slosh Pendulum Damping</label><span id="val-sdamp" class="mono">${d.sloshDamping.toFixed(2)}</span></div>
          <input id="sl-sdamp" type="range" min="0.02" max="0.24" step="0.02" value="${d.sloshDamping}" />
        </div>
      `;
      this.q<HTMLInputElement>('#sl-mass').addEventListener('input', (e) => {
        const v = Number((e.target as HTMLInputElement).value);
        this.q('#val-mass').textContent = `${v.toFixed(1)}x (${(0.45 * v).toFixed(2)} kg)`;
        this.sim.setDisturbance({ payloadMultiplier: v });
      });
      this.q<HTMLInputElement>('#sl-sdamp').addEventListener('input', (e) => {
        const v = Number((e.target as HTMLInputElement).value);
        this.q('#val-sdamp').textContent = v.toFixed(2);
        this.sim.setDisturbance({ sloshDamping: v });
      });
    } else {
      container.innerHTML = `
        <div class="preset-row">
          <button class="mini" data-mu="0.08">❄ Ice (0.08)</button>
          <button class="mini" data-mu="0.25">🪵 Wood (0.25)</button>
          <button class="mini" data-mu="0.48">⬛ Rubber (0.48)</button>
        </div>
        <div class="field" style="margin-top:6px;">
          <div class="field-row"><label>Hidden Surface Friction (μ)</label><span id="val-mu" class="mono">${d.frictionMu.toFixed(2)}</span></div>
          <input id="sl-mu" type="range" min="0.05" max="0.60" step="0.01" value="${d.frictionMu}" />
        </div>
        <div class="field">
          <div class="field-row"><label>Target Bullseye Distance (D)</label><span id="val-dist" class="mono">${d.targetDistance.toFixed(2)} m</span></div>
          <input id="sl-dist" type="range" min="0.80" max="1.45" step="0.05" value="${d.targetDistance}" />
        </div>
      `;
      container.querySelectorAll<HTMLButtonElement>('[data-mu]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const mu = Number(btn.dataset.mu);
          this.q<HTMLInputElement>('#sl-mu').value = String(mu);
          this.q('#val-mu').textContent = mu.toFixed(2);
          this.sim.setDisturbance({ frictionMu: mu });
        });
      });
      this.q<HTMLInputElement>('#sl-mu').addEventListener('input', (e) => {
        const v = Number((e.target as HTMLInputElement).value);
        this.q('#val-mu').textContent = v.toFixed(2);
        this.sim.setDisturbance({ frictionMu: v });
      });
      this.q<HTMLInputElement>('#sl-dist').addEventListener('input', (e) => {
        const v = Number((e.target as HTMLInputElement).value);
        this.q('#val-dist').textContent = `${v.toFixed(2)} m`;
        this.sim.setDisturbance({ targetDistance: v });
      });
    }
  }

  private updateQuickHintChips(): void {
    const wrap = this.q<HTMLElement>('#quick-hint-chips');
    const sc = this.sim.activeScenarioId;
    const hints =
      this.lang === 'ko'
        ? sc === 'baseball'
          ? ['오른쪽으로 많이 휘어져, 부드럽게 받아', '왼쪽으로 커브가 심해, 쿠션 줘']
          : sc === 'bin_sorting'
            ? ['파란 공만 천천히 잡아 Bin B로 옮겨', '빨간 공 건드리지 말고 높이 들어 올려']
            : sc === 'slosh_cup'
              ? ['컵이 아주 무거워, 천천히 옮겨', '출렁이지 않게 조심해서 천천히']
              : ['바닥이 얼음판이야, 아주 살살 쳐', '고무매트야, 더 세게 쳐']
        : sc === 'baseball'
          ? ['Curves right a lot, soft catch', 'Strong left spin, absorb impact']
          : sc === 'bin_sorting'
            ? ['Pick only the BLUE ball to Bin B', 'Lift high over walls, avoid RED balls']
            : sc === 'slosh_cup'
              ? ['Cup is very heavy, move slowly', 'Be careful, avoid spilling']
              : ['Surface is ice, hit very softly', 'Rubber mat, hit harder'];

    wrap.innerHTML = '';
    for (const h of hints) {
      const btn = document.createElement('button');
      btn.className = 'quick-chip';
      btn.textContent = h;
      btn.addEventListener('click', () => this.handleUserHint(h));
      wrap.appendChild(btn);
    }
  }

  private updateFootprintCard(): void {
    const fp = this.sim.getFootprint();
    this.q('#stat-params').textContent = `${formatCount(fp.paramCount)} · ${formatSizeKB(fp.sizeKB)}`;
    this.q('#stat-flops').textContent = formatFlops(fp.flopsPerStep);
    this.q('#stat-latency').textContent = `${fp.avgInferenceMs.toFixed(fp.avgInferenceMs < 1 ? 3 : 1)} ms`;

    const badge = this.q<HTMLElement>('#adapt-badge');
    if (fp.oneShotCapable) {
      const internal = this.sim.getAgent().getInternalState();
      badge.textContent = `21-DoF · 1-Shot: ${internal.adaptationCount}`;
      badge.style.color = '#10b981';
    } else {
      badge.textContent = fp.latencyInjectionMs > 0 ? `Delay ${fp.latencyInjectionMs}ms` : 'Static (No Adapt)';
      badge.style.color = '#f97316';
    }

    // Live lightweighting % badges vs. top 3 paper heavy baselines (MLP-256, Diffusion 1.74M, ACT 3.12M)
    const keySet = new Set<AgentKind>(['heavy_mlp256', 'diffusion_cpu', 'act_tf_cpu']);
    const rows = this.sim.getPaperComparisonSummary().filter((r) => keySet.has(r.kind));
    const grid = this.q<HTMLElement>('#mini-savings-grid');
    grid.innerHTML = rows
      .map(
        (r) => `
        <div class="mini-saving-pill" title="Digital DNA vs. ${r.name}">
          <div class="lbl">vs ${r.shortName}</div>
          <div class="val">-${r.paramReductionPct}%</div>
          <div class="sub">FLOPs -${r.flopsReductionPct}%</div>
        </div>`
      )
      .join('');
  }

  private renderBenchmarkModal(rows: ModelComparisonRow[]): void {
    const baselines = rows.filter((r) =>
      r.kind === 'heavy_mlp256' || r.kind === 'diffusion_cpu' || r.kind === 'act_tf_cpu'
    );
    const kpiRows = baselines.length > 0 ? baselines : rows.filter((r) => r.kind !== 'digital_dna').slice(0, 3);
    const kpiWrap = this.q<HTMLElement>('#bench-kpi-cards');
    kpiWrap.innerHTML = kpiRows
      .map(
        (b) => `
        <div class="bench-kpi">
          <div class="bench-kpi-title">Digital DNA vs. ${b.shortName}</div>
          <div class="bench-kpi-big">-${b.paramReductionPct}% Params (${b.paramCompressionX.toLocaleString()}×)</div>
          <div class="bench-kpi-sub">FLOPs: -${b.flopsReductionPct}% (${b.flopsSpeedupX.toLocaleString()}× faster) · Size -${b.sizeReductionPct}%</div>
        </div>`
      )
      .join('');

    const tbody = this.q<HTMLElement>('#bench-table-body');
    tbody.innerHTML = rows
      .map((r) => {
        const isDna = r.kind === 'digital_dna';
        const errStr =
          r.trial1ErrorCm !== undefined && r.trial2ErrorCm !== undefined
            ? `${r.trial1ErrorCm.toFixed(1)} → <strong style="color:${r.trial2ErrorCm < 10 ? '#34d399' : '#fb923c'}">${r.trial2ErrorCm.toFixed(1)}</strong>`
            : '—';
        const energyStr =
          r.trial2EnergyJ !== undefined
            ? `${(r.trial2HandEnergyJ ?? 0).toFixed(1)} / ${r.trial2EnergyJ.toFixed(1)}`
            : '—';
        return `
          <tr class="${isDna ? 'row-proposed' : ''}">
            <td>${isDna ? '⭐ ' : ''}${r.name}</td>
            <td class="mono">${formatCount(r.paramCount)}</td>
            <td class="mono">${formatSizeKB(r.sizeKB)}</td>
            <td class="mono">${formatFlops(r.flopsPerStep)}</td>
            <td class="mono">${formatFlops(r.flopsPerSec500Hz)}/s</td>
            <td class="mono" style="color:${isDna ? '#34d399' : '#cbd5e1'}">${isDna ? 'Baseline (1×)' : `-${r.paramReductionPct}% (${r.paramCompressionX.toLocaleString()}×)`}</td>
            <td class="mono" style="color:${isDna ? '#34d399' : '#7dd3fc'}">${isDna ? 'Baseline (1×)' : `-${r.flopsReductionPct}% (${r.flopsSpeedupX.toLocaleString()}×)`}</td>
            <td class="mono">${errStr}</td>
            <td class="mono">${energyStr}</td>
          </tr>`;
      })
      .join('');

    this.q('#bench-modal-title').textContent = `⚡ Lightweighting & FLOPs Summary — ${this.sim.getScenario().name} (21-DoF: Arm 6 + 5-Finger Hand 15)`;
    this.q('#bench-modal-note').textContent = `시드 ${this.sim.seed} · 500 Hz MuJoCo WASM 실측 · 전체 21개 액추에이터 중 15개(71.4%)가 인간형 5손가락 로봇 손`;
  }

  private updatePhysicsMonitor(): void {
    const est = this.sim.getEstimatedPhysics();
    const truth = this.sim.getTruePhysics();
    const sc = this.sim.activeScenarioId;
    const tbody = this.q<HTMLElement>('#physics-monitor-body');

    const rows: [string, string, string, number][] = [];
    if (sc === 'baseball') {
      const spinMatch = Math.max(0, 100 - Math.abs(est.spinAccelY - truth.spinAccelY) * 28);
      const dampMatch = Math.max(0, 100 - Math.abs(est.softCatchDamping - truth.softCatchDamping) * 75);
      rows.push(['Magnus Spin a_y', `${est.spinAccelY.toFixed(2)} m/s²`, `${truth.spinAccelY.toFixed(2)} m/s²`, spinMatch]);
      rows.push(['Soft-Catch Damp', est.softCatchDamping.toFixed(2), truth.softCatchDamping.toFixed(2), dampMatch]);
      rows.push(['Vision Noise σ', `${this.sim.perceptionNoiseMm} mm`, '0–15 mm', Math.max(20, 100 - this.sim.perceptionNoiseMm * 4)]);
    } else if (sc === 'bin_sorting') {
      const last = this.sim.trialHistory[this.sim.trialHistory.length - 1];
      const d = last?.discrepancy;
      const binSc = this.sim.getBinScenario();
      const liftCm = d?.maxBlueLiftCm ?? 0;
      const redOk = d ? !d.redDistractorDisturbed : true;
      const cleared = d?.redClearedToBinC ?? 0;
      const redLabel =
        binSc.declutterMode === 'single_shot'
          ? redOk
            ? `Intact (${binSc.numRedBalls}/${binSc.numRedBalls})`
            : 'Disturbed'
          : `Bin C: ${cleared} · Bin B ${d?.noRedInBinB === false ? 'Contam.' : 'Clean'}`;
      rows.push(['Blue Ball Lift', `${liftCm.toFixed(1)} cm`, '≥ 13.0 cm', Math.min(100, (liftCm / 15) * 100)]);
      rows.push([`Red Balls (K=${binSc.numRedBalls})`, redLabel, binSc.declutterMode === 'single_shot' ? `Intact (${binSc.numRedBalls})` : 'Bin B Clean', redOk ? 100 : 20]);
      rows.push(['Vision Noise σ', `${this.sim.perceptionNoiseMm} mm`, '0–20 mm', Math.max(20, 100 - this.sim.perceptionNoiseMm * 4)]);
    } else if (sc === 'slosh_cup') {
      const massMatch = Math.max(0, 100 - Math.abs(est.payloadMassKg - truth.payloadMassKg) * 65);
      const freqMatch = Math.max(0, 100 - Math.abs(est.sloshFreqHz - truth.sloshFreqHz) * 60);
      rows.push(['Payload Mass m', `${est.payloadMassKg.toFixed(2)} kg`, `${truth.payloadMassKg.toFixed(2)} kg`, massMatch]);
      rows.push(['Slosh Freq f_n', `${est.sloshFreqHz.toFixed(2)} Hz`, `${truth.sloshFreqHz.toFixed(2)} Hz`, freqMatch]);
    } else {
      const muMatch = Math.max(0, 100 - Math.abs(est.frictionMu - truth.frictionMu) * 320);
      rows.push(['Surface Friction μ', est.frictionMu.toFixed(3), truth.frictionMu.toFixed(3), muMatch]);
    }

    tbody.innerHTML = rows
      .map(
        ([label, eVal, tVal, pct]) => `
        <tr>
          <td>${label}</td>
          <td class="mono" style="color:#38bdf8;">${eVal}</td>
          <td class="mono" style="color:#cbd5e1;">${tVal}</td>
          <td>
            <span class="bar-track"><span class="bar-fill" style="width:${Math.round(pct)}%;background:${pct > 80 ? '#10b981' : pct > 45 ? '#f59e0b' : '#ef4444'};"></span></span>
          </td>
        </tr>`
      )
      .join('');
  }

  private onTrialCompleted(m: TrialMetrics): void {
    this.charts.update(this.sim.trialHistory);
    this.updateFootprintCard();
    this.updatePhysicsMonitor();

    const errEl = this.q<HTMLElement>('#stat-error');
    errEl.textContent = `${m.taskErrorCm.toFixed(1)} cm`;
    errEl.className = `stat-value ${m.success ? 'good' : 'warn'}`;

    const cfgSummary = this.sim.getScenario().getTrialConfigSummary?.();
    const summary =
      this.lang === 'ko'
        ? `Trial ${m.trialIndex} 완료 · 오차 ${m.taskErrorCm.toFixed(1)} cm · 에너지 ${m.mechanicalEnergyJ.toFixed(1)} J (팔 ${m.armEnergyJ.toFixed(1)} J + 손15DoF ${m.handEnergyJ.toFixed(1)} J) · 연산 ${formatFlops(m.flopsPerStep)}/step · ${m.success ? '성공 ✓' : '조정 필요'}${cfgSummary ? ` | ${cfgSummary}` : ''}`
        : `Trial ${m.trialIndex} done · Err ${m.taskErrorCm.toFixed(1)} cm · E ${m.mechanicalEnergyJ.toFixed(1)} J (Arm ${m.armEnergyJ.toFixed(1)} + Hand15 ${m.handEnergyJ.toFixed(1)}) · ${formatFlops(m.flopsPerStep)}/step${cfgSummary ? ` | ${cfgSummary}` : ''}`;
    this.appendChat('sys', summary);

    // At the end of Trial 2 (or 5-trial batch), highlight lightweighting % & FLOPs savings vs. converged heavy baselines!
    if (m.trialIndex === 2 || m.trialIndex === 5) {
      const comp = this.sim.getPaperComparisonSummary();
      const mlp = comp.find((c) => c.kind === 'heavy_mlp256');
      const diff = comp.find((c) => c.kind === 'diffusion_cpu');
      const act = comp.find((c) => c.kind === 'act_tf_cpu');
      if (mlp && diff && act) {
        this.appendChat(
          'sys',
          `⚡ Lightweighting Summary (21-DoF): vs Heavy MLP-256 (-${mlp.paramReductionPct}% Params / -${mlp.flopsReductionPct}% FLOPs) · vs Diffusion 1.74M (-${diff.paramReductionPct}% / -${diff.flopsReductionPct}%) · vs ACT 3.12M (-${act.paramReductionPct}% / -${act.flopsReductionPct}%). Click [📊 Paper Multi-Model Benchmark] for the full comparison table.`
        );
      }
    }

    const inquiry = generateNpcInquiry(m, this.lang);
    if (inquiry) {
      this.appendChat('npc', inquiry);
    }

    // Do not auto-block after 5 trials with an unrequested full 10-model sweep; user clicks [Paper Multi-Model Benchmark] on demand.

    // Auto-stop T1 -> T2 demo recording cleanly right after target trial completes
    if (this.autoRecordTargetTrial > 0 && m.trialIndex >= this.autoRecordTargetTrial && this.videoRecorder.isRecording()) {
      this.autoRecordTargetTrial = 0;
      setTimeout(() => {
        this.videoRecorder.stop();
        this.updateRecordButtonStates();
      }, 350);
    }
  }

  private updateRecordButtonStates(): void {
    const isRec = this.videoRecorder.isRecording();
    const demoBtn = this.q<HTMLButtonElement>('#btn-record-demo');
    const manBtn = this.q<HTMLButtonElement>('#btn-manual-rec');
    demoBtn.classList.toggle('recording', isRec && this.autoRecordTargetTrial > 0);
    demoBtn.textContent = isRec && this.autoRecordTargetTrial > 0 ? '⏹ Recording T1→T2...' : '🎬 Record T1→T2 Video';
    manBtn.classList.toggle('recording', isRec && this.autoRecordTargetTrial === 0);
    manBtn.textContent = isRec ? '⏹ Stop' : '⏺ Rec';
  }

  private openVideoModal(url: string, blob: Blob): void {
    const modal = this.q<HTMLElement>('#video-modal-backdrop');
    const video = this.q<HTMLVideoElement>('#recorded-video-player');
    const title = this.q<HTMLElement>('#video-modal-title');
    const meta = this.q<HTMLElement>('#video-modal-meta');

    title.textContent = `🎬 3D Simulation Video — ${this.sim.getScenario().name}`;
    meta.textContent = `Format: WebM · Size: ${(blob.size / 1024).toFixed(1)} KB · Agent: ${this.sim.getAgent().name}`;
    video.src = url;
    modal.classList.add('open');
    video.play().catch(() => {});
  }

  private appendChat(role: 'npc' | 'user' | 'sys', text: string, badges?: string[]): void {
    const log = this.q<HTMLElement>('#chat-log');
    const div = document.createElement('div');
    div.className = `msg ${role}`;
    const prefix = role === 'npc' ? '🤖 NPC: ' : role === 'user' ? '🧑 You: ' : '📊 ';
    div.textContent = prefix + text;

    if (badges && badges.length > 0) {
      const row = document.createElement('div');
      row.className = 'badge-row';
      for (const b of badges) {
        const span = document.createElement('span');
        span.className = 'mod-badge';
        span.textContent = b;
        row.appendChild(span);
      }
      div.appendChild(row);
    }
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
  }

  private setStatus(text: string): void {
    this.q('#status-pill').textContent = text;
  }

  private updateLiveHud(overlay: RenderTelemetryOverlay): void {
    const m = this.sim.engine.metrics;
    const activeTrial = this.sim.isRunning ? this.sim.trialIndex + 1 : this.sim.trialIndex;
    const cfg = this.sim.getScenario().getTrialConfigSummary?.();
    this.q('#hud-sim-line').textContent = `Trial #${activeTrial} · t = ${m.simTime.toFixed(3)} s · ${this.sim.getAgent().name}${cfg ? ` · ${cfg}` : ''}`;

    if (this.sim.activeScenarioId === 'slosh_cup') {
      const tiltDeg = (Math.hypot(overlay.sloshAngles[0], overlay.sloshAngles[1]) * 180) / Math.PI;
      this.q('#hud-metric-line').textContent = `E_mech: ${m.mechanicalEnergyJ.toFixed(1)} J (Arm ${m.armEnergyJ.toFixed(1)} + Hand15 ${m.handEnergyJ.toFixed(1)}) · Tilt: ${tiltDeg.toFixed(1)}°`;
      this.q<HTMLElement>('#hud-spill-alert').style.display = overlay.sloshSpilling ? 'block' : 'none';
    } else {
      this.q('#hud-metric-line').textContent =
        this.sim.activeScenarioId === 'baseball' || this.sim.activeScenarioId === 'bin_sorting'
          ? `E_mech: ${m.mechanicalEnergyJ.toFixed(1)} J (Arm ${m.armEnergyJ.toFixed(1)} + Hand15 ${m.handEnergyJ.toFixed(1)}) · Hand Touch: ${m.handContact.activePartsCount}/6 · Force: ${m.handContact.totalHandForceN.toFixed(1)} N`
          : `E_mech: ${m.mechanicalEnergyJ.toFixed(1)} J (Arm ${m.armEnergyJ.toFixed(1)} + Hand15 ${m.handEnergyJ.toFixed(1)}) · Impact: ${m.peakImpactN.toFixed(1)} N`;
      this.q<HTMLElement>('#hud-spill-alert').style.display = 'none';
    }
  }

  private startLoop(): void {
    const frame = () => {
      if (!this.tickInFlight) {
        this.tickInFlight = true;
        this.sim
          .tickPhysicsAsync(8)
          .then((overlay) => {
            this.renderer.syncAndRender(this.sim.engine, overlay);
            this.updateLiveHud(overlay);

            if (this.videoRecorder.isRecording()) {
              const m = this.sim.engine.metrics;
              const curTrial = this.sim.isRunning ? this.sim.trialIndex + 1 : Math.max(1, this.sim.trialIndex);
              const last = this.sim.trialHistory[this.sim.trialHistory.length - 1];
              const customHud = (window as unknown as { __videoHudOverride?: { title?: string; tag?: string; color?: string } }).__videoHudOverride;
              const statusTag =
                customHud?.tag ??
                (curTrial === 1
                  ? 'TRIAL 1 · UNADAPTED'
                  : `TRIAL ${curTrial} · 1-SHOT ADAPTED`);
              const statusColor = customHud?.color ?? (curTrial === 1 ? '#f97316' : '#10b981');
              const touchStr =
                this.sim.activeScenarioId === 'baseball'
                  ? ` | Touch:${m.handContact.activePartsCount}/6`
                  : '';
              const lastErrStr = last
                ? ` | Last:${last.success ? 'SUCCESS' : `${last.taskErrorCm.toFixed(1)}cm`}`
                : '';
              this.videoRecorder.captureFrame(this.renderer.renderer.domElement, {
                title: customHud?.title ?? `Digital DNA 3D Simulator — ${this.sim.getScenario().name}`,
                subtitle: `Trial #${curTrial} | t=${m.simTime.toFixed(2)}s | E=${m.mechanicalEnergyJ.toFixed(1)}J (Hand ${m.handEnergyJ.toFixed(1)}J)${touchStr}${lastErrStr}`,
                statusTag,
                statusColor
              });
            }

            this.fpsFrames += 1;
            const now = performance.now();
            if (now - this.fpsLastTime >= 600) {
              this.currentFps = Math.round((this.fpsFrames * 1000) / (now - this.fpsLastTime));
              this.q('#fps-pill').textContent = `${this.currentFps} FPS / 500 Hz`;
              this.fpsFrames = 0;
              this.fpsLastTime = now;
            }
          })
          .catch((err) => {
            console.error('[tickPhysicsAsync]', err);
          })
          .finally(() => {
            this.tickInFlight = false;
          });
      }

      this.rafId = requestAnimationFrame(frame);
    };
    this.rafId = requestAnimationFrame(frame);
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    this.renderer.dispose();
    this.charts.destroy();
  }
}
