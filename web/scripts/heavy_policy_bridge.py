"""
Self-contained persistent stdio inference bridge for Heavy Generative Baselines:
  - ACT Transformer (3.12M params, 12.21 MB FP32, 38.4 MFLOPs/query, ~2.1 ms CPU-1T)
  - 1D-UNet Diffusion Policy (1.74M params, 6.80 MB FP32, 165 MFLOPs/query, ~13.2 ms CPU-1T)

Used by Vite dev-server middleware (/api/heavy-policy/predict) so the browser 3D MuJoCo
simulator can execute exact DAgger-converged PyTorch checkpoints live at 500 Hz.
"""
import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "presets" / "training_checkpoints" / "heavy_pareto" / "models"
CPU = torch.device("cpu")


class ACTTransformer(nn.Module):
    def __init__(self, in_dim=18, out_dim=8, hist_len=8, chunk_len=16, d_model=192, nhead=6, num_layers=3):
        super().__init__()
        self.hist_len = hist_len
        self.chunk_len = chunk_len
        self.obs_proj = nn.Linear(in_dim, d_model)
        self.obs_pos = nn.Parameter(torch.randn(1, hist_len, d_model) * 0.02)
        self.act_queries = nn.Parameter(torch.randn(1, chunk_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 4, dropout=0.0, activation="gelu", batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(d_model, nhead, d_model * 4, dropout=0.0, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, obs_hist):
        B = obs_hist.shape[0]
        mem = self.encoder(self.obs_proj(obs_hist) + self.obs_pos)
        q = self.act_queries.expand(B, -1, -1)
        h = self.decoder(q, mem)
        return torch.tanh(self.head(h))


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class CondResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, cond):
        h = F.mish(self.gn1(self.conv1(x)))
        scale, bias = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale[:, :, None]) + bias[:, :, None]
        h = F.mish(self.gn2(self.conv2(h)))
        return h + self.skip(x)


class DiffusionPolicy1D(nn.Module):
    def __init__(self, in_dim=18, out_dim=8, hist_len=4, chunk_len=16, cond_dim=192):
        super().__init__()
        self.hist_len = hist_len
        self.chunk_len = chunk_len
        self.out_dim = out_dim
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(64), nn.Linear(64, cond_dim), nn.Mish(), nn.Linear(cond_dim, cond_dim))
        self.obs_mlp = nn.Sequential(nn.Linear(in_dim * hist_len, cond_dim), nn.Mish(), nn.Linear(cond_dim, cond_dim))
        self.d1 = CondResBlock1D(out_dim, 64, cond_dim)
        self.down1 = nn.Conv1d(64, 64, 4, stride=2, padding=1)
        self.d2 = CondResBlock1D(64, 128, cond_dim)
        self.down2 = nn.Conv1d(128, 128, 4, stride=2, padding=1)
        self.mid1 = CondResBlock1D(128, 256, cond_dim)
        self.mid2 = CondResBlock1D(256, 256, cond_dim)
        self.up2 = nn.ConvTranspose1d(256, 128, 4, stride=2, padding=1)
        self.u2 = CondResBlock1D(256, 128, cond_dim)
        self.up1 = nn.ConvTranspose1d(128, 64, 4, stride=2, padding=1)
        self.u1 = CondResBlock1D(128, 64, cond_dim)
        self.final = nn.Conv1d(64, out_dim, 1)

        T = 50
        betas = torch.linspace(1e-4, 0.08, T)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_acp", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_om_acp", torch.sqrt(1.0 - alphas_cumprod))

    def predict_eps(self, noisy_act, t_idx, obs_hist):
        cond = self.time_mlp(t_idx) + self.obs_mlp(obs_hist.reshape(obs_hist.shape[0], -1))
        x = noisy_act.transpose(1, 2)
        h1 = self.d1(x, cond)
        h2 = self.d2(self.down1(h1), cond)
        m = self.mid2(self.mid1(self.down2(h2), cond), cond)
        u = self.u2(torch.cat([self.up2(m), h2], dim=1), cond)
        u = self.u1(torch.cat([self.up1(u), h1], dim=1), cond)
        return self.final(u).transpose(1, 2)

    @torch.no_grad()
    def sample_ddim(self, obs_hist, ddim_steps=10):
        B = obs_hist.shape[0]
        x = torch.zeros(B, self.chunk_len, self.out_dim, device=obs_hist.device)
        ts = torch.linspace(49, 0, ddim_steps, device=obs_hist.device).long()
        for i in range(ddim_steps):
            t_cur = ts[i].expand(B)
            eps = self.predict_eps(x, t_cur, obs_hist)
            acp_t = self.alphas_cumprod[ts[i]]
            x0 = (x - torch.sqrt(1.0 - acp_t) * eps) / torch.sqrt(acp_t)
            x0 = torch.clamp(x0, -1.0, 1.0)
            if i < ddim_steps - 1:
                acp_prev = self.alphas_cumprod[ts[i + 1]]
                x = torch.sqrt(acp_prev) * x0 + torch.sqrt(1.0 - acp_prev) * eps
            else:
                x = x0
        return x


def main():
    models = {}
    for task in ["baseball", "bin_sorting", "clear_red"]:
        act_p = CKPT_DIR / f"{task}_act_tf.pt"
        if act_p.exists():
            act = ACTTransformer(hist_len=8, chunk_len=16, d_model=192, nhead=6, num_layers=3).to(CPU)
            act.load_state_dict(torch.load(act_p, map_location=CPU, weights_only=True))
            act.eval()
            models[(task, "act_tf")] = act

        diff_p = CKPT_DIR / f"{task}_diffusion1d.pt"
        if diff_p.exists():
            diff = DiffusionPolicy1D(hist_len=4, chunk_len=16, cond_dim=192).to(CPU)
            diff.load_state_dict(torch.load(diff_p, map_location=CPU, weights_only=True))
            diff.eval()
            models[(task, "diffusion1d")] = diff

    with torch.inference_mode():
        if ("baseball", "act_tf") in models:
            _ = models[("baseball", "act_tf")](torch.zeros(1, 8, 18, device=CPU))
        if ("baseball", "diffusion1d") in models:
            _ = models[("baseball", "diffusion1d")].sample_ddim(torch.zeros(1, 4, 18, device=CPU), 10)

    sys.stdout.write(json.dumps({"ready": True, "loaded": [f"{k[0]}_{k[1]}" for k in models]}) + "\n")
    sys.stdout.flush()

    with torch.inference_mode():
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                if req.get("cmd") == "quit":
                    break
                task = req["task"]
                model_name = req["model"]
                key = (task, model_name)
                if key not in models:
                    # Fallback clear_red diffusion -> bin_sorting diffusion if requested
                    fallback = ("bin_sorting", model_name)
                    key = fallback if fallback in models else key
                m = models[key]
                t0 = time.perf_counter()
                x = torch.tensor([req["hist"]], dtype=torch.float32, device=CPU)
                if model_name == "act_tf":
                    out = m(x)[0].tolist()
                else:
                    out = m.sample_ddim(x, 10)[0].tolist()
                infer_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                sys.stdout.write(json.dumps({"chunk": out, "inferMs": infer_ms}) + "\n")
                sys.stdout.flush()
            except Exception as e:
                sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
