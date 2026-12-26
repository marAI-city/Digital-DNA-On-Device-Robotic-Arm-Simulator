"""
Shared PyTorch model definitions & dataset utilities for the converged heavy baseline suite:
  - HeavyMLP (18 -> 256 -> 256 -> 8, 72,712 params)
  - HeavyLSTM (18 -> 128 LSTM -> 8, 76,808 params)
  - ACTTransformer (hist_len=8 -> chunk_len=16, d_model=192, 3+3 layers, 3,124,808 params)
  - DiffusionPolicy1D (1D-UNet FiLM [64, 128, 256], hist_len=4 -> chunk_len=16, 10 DDIM steps, 1,741,576 params)
Self-contained inside web/scripts/ with zero external machine-specific path dependencies.
"""
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class HeavyMLP(nn.Module):
    def __init__(self, in_dim=18, hid=256, out_dim=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.Tanh(),
            nn.Linear(hid, hid),
            nn.Tanh(),
            nn.Linear(hid, out_dim),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


class HeavyLSTM(nn.Module):
    def __init__(self, in_dim=18, hid=128, out_dim=8):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hid, num_layers=1, batch_first=True)
        self.head = nn.Linear(hid, out_dim)

    def forward(self, x, state=None):
        y, next_state = self.lstm(x, state)
        return torch.tanh(self.head(y)), next_state


class ACTTransformer(nn.Module):
    """Action-Chunking Transformer: obs history L=8 -> action chunk H=16 x 8."""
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
    """Conditional 1D-UNet Diffusion Policy: obs_hist [B,4,18] -> action chunk [B,16,8]."""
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


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def build_window_dataset(obs, act, lens, hist_len, chunk_len, stride=2):
    X_list, Y_list = [], []
    offset = 0
    for L in lens:
        o_ep = obs[offset:offset + L]
        a_ep = act[offset:offset + L]
        offset += L
        for t in range(0, L - chunk_len, stride):
            idxs = [max(0, t - (hist_len - 1 - k)) for k in range(hist_len)]
            X_list.append(o_ep[idxs])
            Y_list.append(a_ep[t:t + chunk_len])
    return np.asarray(X_list, dtype=np.float32), np.asarray(Y_list, dtype=np.float32)


def build_seq_dataset(obs, act, lens, seq_len=96, stride=48):
    X_list, Y_list = [], []
    offset = 0
    for L in lens:
        o_ep = obs[offset:offset + L]
        a_ep = act[offset:offset + L]
        offset += L
        for t in range(0, L - seq_len + 1, stride):
            X_list.append(o_ep[t:t + seq_len])
            Y_list.append(a_ep[t:t + seq_len])
        if L >= seq_len:
            X_list.append(o_ep[L - seq_len:L])
            Y_list.append(a_ep[L - seq_len:L])
    return np.asarray(X_list, dtype=np.float32), np.asarray(Y_list, dtype=np.float32)


def export_mlp_json(model, out_path):
    sd = {k: v.detach().cpu().numpy().tolist() for k, v in model.state_dict().items()}
    Path(out_path).write_text(json.dumps(sd), encoding="utf-8")
