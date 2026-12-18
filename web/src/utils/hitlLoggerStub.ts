import type { TrialMetrics } from '../types';

export interface RemoteHitlLoggerConfig {
  enabled: boolean;
  webhookUrl: string;
  apiKey?: string;
}

/**
 * Optional pluggable Webhook / Supabase client stub for crowdsourced HITL experiment logging.
 * Disabled by default to strictly maintain the Zero-Server architecture; local JSON/CSV export is always active.
 */
export class HitlLoggerStub {
  private config: RemoteHitlLoggerConfig = {
    enabled: false,
    webhookUrl: ''
  };

  configure(cfg: Partial<RemoteHitlLoggerConfig>): void {
    this.config = { ...this.config, ...cfg };
  }

  isEnabled(): boolean {
    return this.config.enabled && this.config.webhookUrl.trim().length > 0;
  }

  async sendTrialRecord(record: TrialMetrics): Promise<boolean> {
    if (!this.isEnabled()) return false;
    try {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (this.config.apiKey) {
        headers['Authorization'] = `Bearer ${this.config.apiKey}`;
      }
      const res = await fetch(this.config.webhookUrl, {
        method: 'POST',
        headers,
        body: JSON.stringify(record)
      });
      return res.ok;
    } catch {
      return false;
    }
  }
}
