/**
 * 100% Client-Side 3D Experiment Video Recorder (Zero Server).
 * Composites the live Three.js WebGL canvas with a crisp JCDE engineering HUD caption bar
 * onto an offscreen 2D canvas and encodes to WebM via MediaRecorder for instant playback & download.
 */
export interface VideoHudOverlayInfo {
  title: string;
  subtitle: string;
  statusTag: string;
  statusColor: string;
}

export class ExperimentVideoRecorder {
  private compositeCanvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private recorder: MediaRecorder | null = null;
  private chunks: BlobPart[] = [];
  private recording = false;
  private lastBlobUrl: string | null = null;
  private lastBlob: Blob | null = null;
  private onCompleteCb: ((url: string, blob: Blob) => void) | null = null;

  constructor(width = 960, height = 600) {
    this.compositeCanvas = document.createElement('canvas');
    this.compositeCanvas.width = width;
    this.compositeCanvas.height = height;
    const ctx = this.compositeCanvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas context unavailable for video recorder');
    this.ctx = ctx;
  }

  isRecording(): boolean {
    return this.recording;
  }

  start(sourceCanvas: HTMLCanvasElement, onComplete: (url: string, blob: Blob) => void): boolean {
    if (this.recording) return false;
    if (typeof MediaRecorder === 'undefined' || !this.compositeCanvas.captureStream) {
      return false;
    }

    const w = Math.max(640, Math.min(1280, sourceCanvas.width || 960));
    const h = Math.max(420, Math.min(800, sourceCanvas.height || 600));
    this.compositeCanvas.width = w;
    this.compositeCanvas.height = h;

    this.chunks = [];
    this.onCompleteCb = onComplete;

    const mimeCandidates = [
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8',
      'video/webm'
    ];
    const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? '';

    const stream = this.compositeCanvas.captureStream(30);
    this.recorder = mimeType
      ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 4_500_000 })
      : new MediaRecorder(stream);

    this.recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        this.chunks.push(ev.data);
      }
    };

    this.recorder.onstop = () => {
      const blob = new Blob(this.chunks, { type: this.recorder?.mimeType || 'video/webm' });
      if (this.lastBlobUrl) URL.revokeObjectURL(this.lastBlobUrl);
      this.lastBlob = blob;
      this.lastBlobUrl = URL.createObjectURL(blob);
      this.recording = false;
      this.onCompleteCb?.(this.lastBlobUrl, blob);
    };

    this.recording = true;
    this.recorder.start(100);
    return true;
  }

  captureFrame(sourceCanvas: HTMLCanvasElement, hud: VideoHudOverlayInfo): void {
    if (!this.recording) return;
    const { width: w, height: h } = this.compositeCanvas;
    const ctx = this.ctx;

    // Draw live Three.js 3D frame
    ctx.drawImage(sourceCanvas, 0, 0, w, h);

    // Top translucent JCDE telemetry caption bar
    ctx.fillStyle = 'rgba(7, 11, 19, 0.78)';
    ctx.fillRect(0, 0, w, 54);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, 54);
    ctx.lineTo(w, 54);
    ctx.stroke();

    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 15px Inter, Segoe UI, sans-serif';
    ctx.fillText(hud.title, 16, 22);

    ctx.fillStyle = '#cbd5e1';
    ctx.font = '12px JetBrains Mono, Consolas, monospace';
    ctx.fillText(hud.subtitle, 16, 42);

    // Right status pill
    ctx.font = '700 12px JetBrains Mono, Consolas, monospace';
    const tagW = Math.max(120, ctx.measureText(hud.statusTag).width + 24);
    const pillX = w - tagW - 16;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
    ctx.fillRect(pillX, 13, tagW, 28);
    ctx.strokeStyle = hud.statusColor;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(pillX, 13, tagW, 28);
    ctx.fillStyle = hud.statusColor;
    ctx.fillText(hud.statusTag, pillX + 12, 31);

    // REC dot bottom-right
    ctx.fillStyle = '#ef4444';
    ctx.beginPath();
    ctx.arc(w - 64, h - 20, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 11px JetBrains Mono, monospace';
    ctx.fillText('3D REC', w - 53, h - 16);
  }

  stop(): void {
    if (!this.recording || !this.recorder) return;
    if (this.recorder.state !== 'inactive') {
      this.recorder.stop();
    }
  }

  getLastRecording(): { url: string; blob: Blob } | null {
    if (!this.lastBlobUrl || !this.lastBlob) return null;
    return { url: this.lastBlobUrl, blob: this.lastBlob };
  }
}
