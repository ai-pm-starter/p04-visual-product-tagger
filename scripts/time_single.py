"""P4-06: time ONE photo at a time, end to end (open image → CLIP embedding → trained layer), the way the
app runs. CPU only (like a free Hugging Face Space), plus the M1 GPU for comparison."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parent.parent
MODEL = "openai/clip-vit-base-patch32"
W = np.load(ROOT / "app" / "models" / "linear_probe.npz")
ids = pd.read_csv(ROOT / "evals" / "results" / "C-gemini-sample-ids.csv")["id"].head(60).tolist()
res = {}
for device in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
    torch.set_num_threads(2 if device == "cpu" else torch.get_num_threads())   # free HF Space: 2 vCPU
    t0 = time.time()
    model = CLIPModel.from_pretrained(MODEL).to(device).eval()
    proc = CLIPProcessor.from_pretrained(MODEL)
    load_s = time.time() - t0
    times = []
    with torch.no_grad():
        for k, i in enumerate(ids):
            t = time.time()
            img = Image.open(ROOT / "data" / "raw" / "images" / f"{i}.jpg").convert("RGB")
            f = model.get_image_features(pixel_values=proc(images=img, return_tensors="pt")["pixel_values"].to(device))
            f = getattr(f, "pooler_output", f)
            f = (f / f.norm(dim=-1, keepdim=True)).float().cpu().numpy()[0]
            for tag in ["category", "baseColour", "gender", "usage", "season"]:
                z = W[f"{tag}__coef"] @ f + W[f"{tag}__intercept"]
                _ = W[f"{tag}__classes"][z.argmax()]
            if k >= 10:                     # skip warm-up
                times.append(time.time() - t)
    res[device] = {"model_load_s": round(load_s, 1), "median_ms": round(1000 * float(np.median(times)), 1),
                   "p95_ms": round(1000 * float(np.percentile(times, 95)), 1), "n": len(times)}
    print(device, res[device], flush=True)
(ROOT / "evals" / "results" / "speed-single-image.json").write_text(json.dumps(res, indent=1))
