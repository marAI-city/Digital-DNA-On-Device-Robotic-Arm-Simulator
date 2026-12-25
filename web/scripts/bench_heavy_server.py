"""
JCDE Digital DNA Benchmark Suite — Persistent stdio inference server for Digital DNA Benchmark Suite Heavy Generative Policies
(ACT Transformer 3.12M & 1D-UNet Diffusion 1.74M loaded strictly from benchmark_suite/heavy_models/).
"""
import json, sys
from pathlib import Path
import torch

torch.set_num_threads(1)

SCRATCH_DIR = Path(r"C:\Users\ahlee\.gemini\antigravity-cli\brain\db925981-356b-49c6-bab2-6a5d13a2ae64\scratch")
sys.path.insert(0, str(SCRATCH_DIR))
from train_heavy_baselines import ACTTransformer, DiffusionPolicy1D

ROOT = Path(r"C:\AgentWork\papers\261218_JCDE_DigitalDNA_RoboticArm")
MODEL_DIR = ROOT / "presets" / "training_checkpoints" / "benchmark_suite" / "heavy_models"
CPU = torch.device("cpu")

models = {}
for task in ["baseball", "bin_sorting", "clear_red"]:
    act_p = MODEL_DIR / f"{task}_act_tf.pt"
    if act_p.exists():
        act = ACTTransformer(hist_len=8, chunk_len=16, d_model=192, nhead=6, num_layers=3).to(CPU)
        act.load_state_dict(torch.load(act_p, map_location=CPU, weights_only=True))
        act.eval()
        models[(task, "act_tf")] = act

    diff_p = MODEL_DIR / f"{task}_diffusion1d.pt"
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

sys.stdout.write(json.dumps({"ready": True, "device": "cpu-1t-r1", "loaded": [f"{k[0]}_{k[1]}" for k in models]}) + "\n")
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
        x = torch.tensor([req["hist"]], dtype=torch.float32, device=CPU)
        if req["model"] == "act_tf":
            out = m(x)[0].tolist()
        else:
            out = m.sample_ddim(x, 10)[0].tolist()
        sys.stdout.write(json.dumps({"chunk": out}) + "\n")
        sys.stdout.flush()
