"""Approach B as a reusable tagger: photo → tags with confidence → auto-accept or human review.

Same steps as the eval (scripts/embed.py + scripts/linear_probe.py), so the app and the eval agree.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

MODELS = Path(__file__).resolve().parent / "models"
CLIP = "openai/clip-vit-base-patch32"
TAGS = ["category", "colour_family", "baseColour", "gender", "usage", "season"]
CORE = ["category", "colour_family"]          # these decide auto-accept vs review (P4-07)
OTHER_CHECK = 0.5                             # other tags get a "check" flag below this
ALWAYS_CHECK = {"season"}                     # mostly not visible in a photo (P4-06)


@dataclass
class Result:
    tags: dict = field(default_factory=dict)      # tag -> {"value", "confidence", "check", "top3"}
    needs_review: bool = False
    reasons: list = field(default_factory=list)
    ms: float = 0.0


class Tagger:
    def __init__(self, device: str = "cpu"):
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()   # loading only the image half skips the text weights: expected, not an error
        self.torch, self.device = torch, device
        # Only CLIP's image half: same image embedding as CLIPModel.get_image_features, about half the memory
        # (matters on free hosting with ~1–2.7 GB RAM).
        self.model = CLIPVisionModelWithProjection.from_pretrained(CLIP).to(device).eval()
        self.proc = CLIPImageProcessor.from_pretrained(CLIP)
        self.W = np.load(MODELS / "linear_probe.npz")
        self.thresholds = json.loads((MODELS / "review_thresholds.json").read_text())["thresholds"]

    def embed(self, img: Image.Image) -> np.ndarray:
        with self.torch.no_grad():
            px = self.proc(images=img.convert("RGB"), return_tensors="pt")["pixel_values"].to(self.device)
            f = self.model(pixel_values=px).image_embeds
            f = f / f.norm(dim=-1, keepdim=True)
        return f.float().cpu().numpy()[0]

    def classify(self, f: np.ndarray) -> Result:
        r = Result()
        for t in TAGS:
            z = self.W[f"{t}__coef"] @ f + self.W[f"{t}__intercept"]
            p = np.exp(z - z.max()); p /= p.sum()
            order = np.argsort(-p)
            classes = self.W[f"{t}__classes"]
            conf = float(p[order[0]])
            if t in CORE:
                check = conf < self.thresholds[t]
            else:
                check = t in ALWAYS_CHECK or conf < OTHER_CHECK
            r.tags[t] = {"value": str(classes[order[0]]), "confidence": conf, "check": bool(check),
                         "top3": [(str(classes[i]), float(p[i])) for i in order[:3]]}
            if t in CORE and check:
                r.needs_review = True
                r.reasons.append(f"{t.replace('_', ' ')} confidence {conf:.0%} is below {self.thresholds[t]:.0%}")
        return r

    def tag(self, img: Image.Image) -> Result:
        t0 = time.time()
        r = self.classify(self.embed(img))
        r.ms = (time.time() - t0) * 1000
        return r
