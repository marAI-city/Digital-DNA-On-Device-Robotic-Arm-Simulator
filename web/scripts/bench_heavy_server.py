"""
Persistent stdio inference server for Heavy Generative Policies
(ACT Transformer 3.12M & 1D-UNet Diffusion 1.74M loaded from presets/training_checkpoints/benchmark_suite/heavy_models/).
Supports optional --device=cpu|cuda (default cpu, single-threaded for deterministic edge-CPU parity).
"""
import json
import os
import sys
from pathlib import Path
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
from heavy_policy_models import ACTTransformer, DiffusionPolicy1D

DEV_ARG = os.environ.get("HEAVY_SERVER_DEVICE", "cpu")
if "--cuda" in sys.argv and torch.cuda.is_available():
    DEV_ARG = "cuda"
DEVICE = torch.device(DEV_ARG if (DEV_ARG == "cpu" or torch.cuda.is_available()) else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(1)

MODEL_DIR = Path(os.environ.get("HEAVY_MODEL_DIR", str(ROOT / "presets" / "training_checkpoints" / "benchmark_suite" / "heavy_models")))

models = {}
for task in ["baseball", "bin_sorting", "clear_red"]:
    act_p = MODEL_DIR / f"{task}_act_tf.pt"
    if act_p.exists():
        act = ACTTransformer(hist_len=8, chunk_len=16, d_model=192, nhead=6, num_layers=3).to(DEVICE)
        act.load_state_dict(torch.load(act_p, map_location=DEVICE, weights_only=True))
        act.eval()
        models[(task, "act_tf")] = act

    diff_p = MODEL_DIR / f"{task}_diffusion1d.pt"
    if diff_p.exists():
        diff = DiffusionPolicy1D(hist_len=4, chunk_len=16, cond_dim=192).to(DEVICE)
        diff.load_state_dict(torch.load(diff_p, map_location=DEVICE, weights_only=True))
        diff.eval()
        models[(task, "diffusion1d")] = diff

with torch.inference_mode():
    if ("baseball", "act_tf") in models:
        _ = models[("baseball", "act_tf")](torch.zeros(1, 8, 18, device=DEVICE))
    if ("baseball", "diffusion1d") in models:
        _ = models[("baseball", "diffusion1d")].sample_ddim(torch.zeros(1, 4, 18, device=DEVICE), 10)

sys.stdout.write(json.dumps({"ready": True, "device": str(DEVICE), "loaded": [f"{k[0]}_{k[1]}" for k in models]}) + "\n")
sys.stdout.flush()

with torch.inference_mode():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        key = (req["task"], req["model"])
        m = models[key]
        x = torch.tensor([req["hist"]], dtype=torch.float32, device=DEVICE)
        if req["model"] == "act_tf":
            out = m(x)[0].tolist()
        else:
            out = m.sample_ddim(x, 10)[0].tolist()
        sys.stdout.write(json.dumps({"chunk": out}) + "\n")
        sys.stdout.flush()
