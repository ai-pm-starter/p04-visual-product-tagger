"""P4-03/04: compute CLIP image embeddings for every product photo, once.

Output (git-ignored): data/cache/<model>-image.npy (float16, L2-normalised, 512 numbers per image) and
data/cache/<model>-ids.npy, in the order of data/labels.csv. Both approach A (zero-shot) and B (linear probe)
reuse them, so the slow part runs only once.

Usage: python scripts/embed.py   (about 5–15 min on an M1; downloads the CLIP model, ~600 MB, on first run)
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parent.parent
MODEL = "openai/clip-vit-base-patch32"
TAG = "clip-vitb32"
BATCH = 128
device = "mps" if torch.backends.mps.is_available() else "cpu"

ids = pd.read_csv(ROOT / "data" / "labels.csv", usecols=["id"])["id"].to_numpy()
model = CLIPModel.from_pretrained(MODEL).to(device).eval()
proc = CLIPProcessor.from_pretrained(MODEL)

out = np.zeros((len(ids), model.config.projection_dim), dtype=np.float16)
t0 = time.time()
with torch.no_grad():
    for s in tqdm(range(0, len(ids), BATCH), mininterval=30):
        batch = ids[s:s + BATCH]
        imgs = [Image.open(ROOT / "data" / "raw" / "images" / f"{i}.jpg").convert("RGB") for i in batch]
        px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(device)
        f = model.get_image_features(pixel_values=px)
        f = getattr(f, "pooler_output", f)   # transformers 5 returns a wrapper; the 512-d embedding is here
        f = f / f.norm(dim=-1, keepdim=True)
        out[s:s + len(batch)] = f.float().cpu().numpy().astype(np.float16)
secs = time.time() - t0
cache = ROOT / "data" / "cache"
cache.mkdir(parents=True, exist_ok=True)
np.save(cache / f"{TAG}-image.npy", out)
np.save(cache / f"{TAG}-ids.npy", ids)
print(f"{len(ids):,} images in {secs:.0f} s on {device} ({secs / len(ids) * 1000:.1f} ms per image)")
