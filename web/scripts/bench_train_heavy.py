"""
JCDE Digital DNA Benchmark Suite — Clean Validation-Selected Heavy Baseline Trainer (RTX 3090)

Trains converged heavy baselines on demonstrations + DAgger trajectories collected from
the new V_val-selected Digital DNA Benchmark Suite Digital DNA teachers (strictly disjoint seeds 31001..33999):
  - Heavy MLP-256 (72,712 params)
  - Heavy LSTM-128 (76,808 params)
  - ACT-Style Transformer (3,124,808 params)
  - 1D-UNet Diffusion Policy (1,741,576 params)

Enforces strict 90% train / 10% internal validation episode split for checkpoint selection
(NEVER touches held-out test seeds 50001..50100 or 60001..60100!).
Saves checkpoints to presets/training_checkpoints/benchmark_suite/heavy_models/ without overwriting legacy files.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

SCRATCH_DIR = Path(r"C:\Users\ahlee\.gemini\antigravity-cli\brain\db925981-356b-49c6-bab2-6a5d13a2ae64\scratch")
sys.path.insert(0, str(SCRATCH_DIR))
from train_heavy_baselines import (
    HeavyMLP, HeavyLSTM, ACTTransformer, DiffusionPolicy1D,
    build_seq_dataset, build_window_dataset, export_mlp_json, count_params, DEVICE
)

ROOT = Path(r"C:\AgentWork\papers\261218_JCDE_DigitalDNA_RoboticArm")
REV_DIR = ROOT / "presets" / "training_checkpoints" / "benchmark_suite"
DEMO_DIR = REV_DIR / "heavy_demos"
MODEL_DIR = REV_DIR / "heavy_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_demo(name: str):
    obs = np.fromfile(DEMO_DIR / f"{name}_obs.f32", dtype=np.float32).reshape(-1, 18)
    act = np.fromfile(DEMO_DIR / f"{name}_act.f32", dtype=np.float32).reshape(-1, 8)
    lens = np.fromfile(DEMO_DIR / f"{name}_lens.i32", dtype=np.int32)
    return obs, act, lens


def split_episodes(obs, act, lens, val_frac=0.10, seed=42):
    rng = np.random.default_rng(seed)
    n_ep = len(lens)
    perm = rng.permutation(n_ep)
    n_val = max(5, int(round(n_ep * val_frac)))
    val_set = set(perm[:n_val].tolist())
    tr_o, tr_a, tr_l = [], [], []
    va_o, va_a, va_l = [], [], []
    off = 0
    for i, L in enumerate(lens):
        o_seg = obs[off:off + L]
        a_seg = act[off:off + L]
        off += L
        if i in val_set:
            va_o.append(o_seg); va_a.append(a_seg); va_l.append(L)
        else:
            tr_o.append(o_seg); tr_a.append(a_seg); tr_l.append(L)
    return (
        np.concatenate(tr_o, axis=0), np.concatenate(tr_a, axis=0), np.array(tr_l, dtype=np.int32),
        np.concatenate(va_o, axis=0), np.concatenate(va_a, axis=0), np.array(va_l, dtype=np.int32),
    )


def train_suite(task_name: str, train_diffusion: bool = True):
    obs, act, lens = load_demo(task_name)
    tr_o, tr_a, tr_l, va_o, va_a, va_l = split_episodes(obs, act, lens, val_frac=0.10, seed=2026)
    print(f"\n=== [{task_name.upper()}] Total={len(lens)} eps ({len(obs)} steps) | Train={len(tr_l)} | Val={len(va_l)} ===")
    meta = {"episodes": int(len(lens)), "steps": int(len(obs)), "trainEps": int(len(tr_l)), "valEps": int(len(va_l)), "models": {}}

    # 1. Heavy MLP-256
    t0 = time.perf_counter()
    torch.manual_seed(101)
    mlp = HeavyMLP().to(DEVICE)
    Xt, Yt = torch.from_numpy(tr_o).to(DEVICE), torch.from_numpy(tr_a).to(DEVICE)
    Xv, Yv = torch.from_numpy(va_o).to(DEVICE), torch.from_numpy(va_a).to(DEVICE)
    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
    best_vl, best_sd = 1e9, None
    bs = 2048
    for ep in range(35):
        mlp.train()
        perm = torch.randperm(len(Xt), device=DEVICE)
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            pred = mlp(Xt[idx] + torch.randn_like(Xt[idx]) * 0.012)
            loss = F.mse_loss(pred, Yt[idx]) + 0.25 * F.l1_loss(pred, Yt[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
        mlp.eval()
        with torch.no_grad():
            vl = float((F.mse_loss(mlp(Xv), Yv) + 0.25 * F.l1_loss(mlp(Xv), Yv)).item())
        if vl < best_vl:
            best_vl = vl
            best_sd = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
    mlp.load_state_dict(best_sd)
    torch.save(best_sd, MODEL_DIR / f"{task_name}_mlp256.pt")
    export_mlp_json(mlp, MODEL_DIR / f"{task_name}_mlp256.json")
    meta["models"]["mlp256"] = {"params": count_params(mlp), "bestValLoss": round(best_vl, 6), "sec": round(time.perf_counter() - t0, 1)}
    print(f"  [MLP-256] params={count_params(mlp)} bestValLoss={best_vl:.5f} ({time.perf_counter() - t0:.1f}s)")

    # 2. Heavy LSTM-128
    t0 = time.perf_counter()
    torch.manual_seed(101)
    lstm = HeavyLSTM().to(DEVICE)
    Xst, Yst = build_seq_dataset(tr_o, tr_a, tr_l, seq_len=128, stride=64)
    Xsv, Ysv = build_seq_dataset(va_o, va_a, va_l, seq_len=128, stride=64)
    Xst_t, Yst_t = torch.from_numpy(Xst).to(DEVICE), torch.from_numpy(Yst).to(DEVICE)
    Xsv_t, Ysv_t = torch.from_numpy(Xsv).to(DEVICE), torch.from_numpy(Ysv).to(DEVICE)
    opt = torch.optim.AdamW(lstm.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
    best_vl, best_sd = 1e9, None
    bs = 128
    for ep in range(45):
        lstm.train()
        perm = torch.randperm(len(Xst_t), device=DEVICE)
        for i in range(0, len(Xst_t), bs):
            idx = perm[i:i + bs]
            pred, _ = lstm(Xst_t[idx] + torch.randn_like(Xst_t[idx]) * 0.012)
            loss = F.mse_loss(pred, Yst_t[idx]) + 0.25 * F.l1_loss(pred, Yst_t[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
        lstm.eval()
        with torch.no_grad():
            pv, _ = lstm(Xsv_t)
            vl = float((F.mse_loss(pv, Ysv_t) + 0.25 * F.l1_loss(pv, Ysv_t)).item())
        if vl < best_vl:
            best_vl = vl
            best_sd = {k: v.detach().cpu().clone() for k, v in lstm.state_dict().items()}
    lstm.load_state_dict(best_sd)
    torch.save(best_sd, MODEL_DIR / f"{task_name}_lstm128.pt")
    export_mlp_json(lstm, MODEL_DIR / f"{task_name}_lstm128.json")
    meta["models"]["lstm128"] = {"params": count_params(lstm), "bestValLoss": round(best_vl, 6), "sec": round(time.perf_counter() - t0, 1)}
    print(f"  [LSTM-128] params={count_params(lstm)} bestValLoss={best_vl:.5f} ({time.perf_counter() - t0:.1f}s)")

    # 3. ACT Transformer
    t0 = time.perf_counter()
    torch.manual_seed(101)
    act_m = ACTTransformer(hist_len=8, chunk_len=16, d_model=192, nhead=6, num_layers=3).to(DEVICE)
    Xwt, Ywt = build_window_dataset(tr_o, tr_a, tr_l, hist_len=8, chunk_len=16, stride=3)
    Xwv, Ywv = build_window_dataset(va_o, va_a, va_l, hist_len=8, chunk_len=16, stride=6)
    Xwt_t, Ywt_t = torch.from_numpy(Xwt).to(DEVICE), torch.from_numpy(Ywt).to(DEVICE)
    Xwv_t, Ywv_t = torch.from_numpy(Xwv).to(DEVICE), torch.from_numpy(Ywv).to(DEVICE)
    opt = torch.optim.AdamW(act_m.parameters(), lr=6e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22)
    best_vl, best_sd = 1e9, None
    bs = 512
    for ep in range(22):
        act_m.train()
        perm = torch.randperm(len(Xwt_t), device=DEVICE)
        for i in range(0, len(Xwt_t), bs):
            idx = perm[i:i + bs]
            pred = act_m(Xwt_t[idx] + torch.randn_like(Xwt_t[idx]) * 0.01)
            loss = F.mse_loss(pred, Ywt_t[idx]) + 0.25 * F.l1_loss(pred, Ywt_t[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
        act_m.eval()
        with torch.no_grad():
            vl_sum, cnt = 0.0, 0
            for i in range(0, len(Xwv_t), 512):
                pv = act_m(Xwv_t[i:i + 512])
                vl_sum += float((F.mse_loss(pv, Ywv_t[i:i + 512]) + 0.25 * F.l1_loss(pv, Ywv_t[i:i + 512])).item()) * len(pv)
                cnt += len(pv)
            vl = vl_sum / max(1, cnt)
        if vl < best_vl:
            best_vl = vl
            best_sd = {k: v.detach().cpu().clone() for k, v in act_m.state_dict().items()}
    torch.save(best_sd, MODEL_DIR / f"{task_name}_act_tf.pt")
    meta["models"]["act_tf"] = {"params": count_params(act_m), "bestValLoss": round(best_vl, 6), "sec": round(time.perf_counter() - t0, 1)}
    print(f"  [ACT-3.12M] params={count_params(act_m)} bestValLoss={best_vl:.5f} ({time.perf_counter() - t0:.1f}s)")

    # 4. 1D-UNet Diffusion Policy
    if train_diffusion:
        t0 = time.perf_counter()
        torch.manual_seed(101)
        diff_m = DiffusionPolicy1D(hist_len=4, chunk_len=16, cond_dim=192).to(DEVICE)
        Xdt, Ydt = build_window_dataset(tr_o, tr_a, tr_l, hist_len=4, chunk_len=16, stride=3)
        Xdv, Ydv = build_window_dataset(va_o, va_a, va_l, hist_len=4, chunk_len=16, stride=6)
        Xdt_t, Ydt_t = torch.from_numpy(Xdt).to(DEVICE), torch.from_numpy(Ydt).to(DEVICE)
        Xdv_t, Ydv_t = torch.from_numpy(Xdv).to(DEVICE), torch.from_numpy(Ydv).to(DEVICE)
        opt = torch.optim.AdamW(diff_m.parameters(), lr=5e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
        best_vl, best_sd = 1e9, None
        bs = 512
        for ep in range(25):
            diff_m.train()
            perm = torch.randperm(len(Xdt_t), device=DEVICE)
            for i in range(0, len(Xdt_t), bs):
                idx = perm[i:i + bs]
                xb = Xdt_t[idx] + torch.randn_like(Xdt_t[idx]) * 0.01
                yb = Ydt_t[idx]
                t_idx = torch.randint(0, 50, (len(idx),), device=DEVICE)
                noise = torch.randn_like(yb)
                noisy = diff_m.sqrt_acp[t_idx][:, None, None] * yb + diff_m.sqrt_om_acp[t_idx][:, None, None] * noise
                loss = F.mse_loss(diff_m.predict_eps(noisy, t_idx, xb), noise)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sched.step()
            diff_m.eval()
            with torch.no_grad():
                g = torch.Generator(device=DEVICE).manual_seed(777)
                vl_sum, cnt = 0.0, 0
                for i in range(0, len(Xdv_t), 512):
                    xb, yb = Xdv_t[i:i + 512], Ydv_t[i:i + 512]
                    t_idx = torch.randint(0, 50, (len(xb),), generator=g, device=DEVICE)
                    noise = torch.randn(yb.shape, generator=g, device=DEVICE)
                    noisy = diff_m.sqrt_acp[t_idx][:, None, None] * yb + diff_m.sqrt_om_acp[t_idx][:, None, None] * noise
                    vl_sum += float(F.mse_loss(diff_m.predict_eps(noisy, t_idx, xb), noise).item()) * len(xb)
                    cnt += len(xb)
                vl = vl_sum / max(1, cnt)
            if vl < best_vl:
                best_vl = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in diff_m.state_dict().items()}
        torch.save(best_sd, MODEL_DIR / f"{task_name}_diffusion1d.pt")
        meta["models"]["diffusion1d"] = {"params": count_params(diff_m), "bestValLoss": round(best_vl, 6), "sec": round(time.perf_counter() - t0, 1)}
        print(f"  [Diffusion-1.74M] params={count_params(diff_m)} bestValLoss={best_vl:.5f} ({time.perf_counter() - t0:.1f}s)")

    return meta


if __name__ == "__main__":
    print(f"=== REVISION R1 HEAVY BASELINE TRAINING ON {DEVICE} ===")
    all_meta = {"device": str(DEVICE), "tasks": {}}
    for tname, do_diff in [("baseball", True), ("bin_sorting", True), ("clear_red", False)]:
        if (DEMO_DIR / f"{tname}_obs.f32").exists():
            all_meta["tasks"][tname] = train_suite(tname, train_diffusion=do_diff)
    with open(MODEL_DIR / "heavy_models_r1_meta.json", "w", encoding="utf-8") as f:
        json.dump(all_meta, f, indent=2)
    print("Saved heavy_models_r1_meta.json successfully.")
