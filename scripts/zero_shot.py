"""P4-03, approach A: CLIP zero-shot. No training: each photo is compared with text descriptions of every tag.

For each target, each class gets a few prompt wordings ("a product photo of a t-shirt", ...). Their text
embeddings are averaged, and the photo's tag is the class whose text is closest to the image embedding.
Confidence = softmax over CLIP's similarity scores (CLIP's own temperature).

Needs data/cache/clip-vitb32-image.npy from scripts/embed.py.
Writes evals/results/A-zero-shot-test.csv (predictions + confidence per target, test split) and
evals/results/A-zero-shot-metrics.json.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import CLIPModel, CLIPTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "evals"))
from labels import COLOUR_TO_FAMILY, load_labels  # noqa: E402
from metrics import score  # noqa: E402

MODEL, TAG = "openai/clip-vit-base-patch32", "clip-vitb32"

# Readable names for article types whose label isn't plain English.
NAME_FIX = {"Tshirts": "t-shirt", "Tops": "top", "Kurtas": "kurta", "Kurtis": "kurti", "Jeans": "jeans",
            "Trousers": "trousers", "Shorts": "shorts", "Track Pants": "track pants", "Flip Flops": "flip flops",
            "Lounge Pants": "lounge pants", "Leggings": "leggings", "Briefs": "men's briefs", "Bra": "bra",
            "Trunk": "men's trunk underwear", "Innerwear Vests": "innerwear vest", "Night suits": "night suit",
            "Nightdress": "nightdress", "Capris": "capri pants", "Tunics": "tunic", "Dupatta": "dupatta scarf",
            "Churidar": "churidar pants", "Salwar": "salwar pants", "Kurta Sets": "kurta set", "Sarees": "saree",
            "Lip Gloss": "lip gloss", "Lipstick": "lipstick", "Nail Polish": "nail polish", "Kajal and Eyeliner":
            "kajal eyeliner", "Deodorant": "deodorant spray", "Perfume and Body Mist": "perfume bottle",
            "Fragrance Gift Set": "fragrance gift set", "Sunglasses": "sunglasses", "Ties": "necktie",
            "Cufflinks": "cufflinks", "Socks": "socks", "Caps": "cap", "Belts": "belt", "Wallets": "wallet",
            "Handbags": "handbag", "Backpacks": "backpack", "Clutches": "clutch bag", "Laptop Bag": "laptop bag",
            "Duffel Bag": "duffel bag", "Messenger Bag": "messenger bag", "Watches": "wristwatch",
            "Earrings": "earrings", "Pendant": "pendant necklace", "Necklace and Chains": "necklace",
            "Bangle": "bangle bracelet", "Bracelet": "bracelet", "Ring": "ring", "Casual Shoes": "casual shoe",
            "Sports Shoes": "sports shoe", "Formal Shoes": "formal shoe", "Heels": "high heel shoe",
            "Flats": "flat shoe", "Sandals": "sandal", "Sports Sandals": "sports sandal", "Shirts": "shirt",
            "Sweatshirts": "sweatshirt", "Sweaters": "sweater", "Jackets": "jacket", "Dresses": "dress",
            "Skirts": "skirt", "Waistcoat": "waistcoat", "Blazers": "blazer", "Shoe Accessories": "shoe accessory",
            "Scarves": "scarf", "Stoles": "stole", "Camisoles": "camisole", "Tracksuits": "tracksuit",
            "Jumpsuit": "jumpsuit", "Swimwear": "swimwear", "Rain Jacket": "rain jacket", "Free Gifts": "free gift",
            "Boxers": "boxer shorts", "Face Moisturisers": "face moisturiser cream",
            "Foundation and Primer": "makeup foundation", "Highlighter and Blush": "makeup blush compact"}


def readable(label: str) -> str:
    if label in NAME_FIX:
        return NAME_FIX[label]
    return re.sub(r"s$", "", label.lower())


PROMPTS = {
    "category": (lambda c: readable(c), ["a product photo of a {}.", "a catalogue photo of a {}.", "a photo of a {}, a fashion product."]),
    "baseColour": (lambda c: c.lower(), ["a photo of a {} product.", "a {} coloured fashion item.", "a product in {} colour."]),
    "gender": (lambda c: {"Men": "men", "Women": "women", "Boys": "boys", "Girls": "girls", "Unisex": "both men and women"}[c],
               ["a product for {}.", "a fashion item made for {}.", "a catalogue photo of a product for {}."]),
    "usage": (lambda c: {"Casual": "casual everyday wear", "Sports": "sports and exercise", "Ethnic": "traditional Indian ethnic wear",
                         "Formal": "formal office wear", "Smart Casual": "smart casual wear", "Party": "party wear",
                         "Travel": "travel", "Home": "home use"}.get(c, c.lower()),
              ["a product for {}.", "a fashion item for {}.", "a catalogue photo of a product for {}."]),
    "season": (lambda c: c.lower(), ["a product to wear in {}.", "a {} season fashion item.", "clothing for {}."]),
}


def text_classifier(model, tok, classes, fn, templates, device):
    with torch.no_grad():
        embs = []
        for c in classes:
            t = tok([tpl.format(fn(c)) for tpl in templates], padding=True, return_tensors="pt").to(device)
            e = model.get_text_features(**t)
            e = getattr(e, "pooler_output", e)   # transformers 5 returns a wrapper
            e = e / e.norm(dim=-1, keepdim=True)
            e = e.mean(0)
            embs.append((e / e.norm()).float().cpu().numpy())
    return np.stack(embs)


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    df = load_labels()
    X = np.load(ROOT / "data" / "cache" / f"{TAG}-image.npy").astype(np.float32)
    assert (np.load(ROOT / "data" / "cache" / f"{TAG}-ids.npy") == df["id"].to_numpy()).all()
    test = df["split"].to_numpy() == "test"
    Xt, dt = X[test], df[test].reset_index(drop=True)

    model = CLIPModel.from_pretrained(MODEL).to(device).eval()
    tok = CLIPTokenizer.from_pretrained(MODEL)
    scale = model.logit_scale.exp().item()
    out = dt[["id"]].copy()
    t0 = time.time()
    for target, (fn, templates) in PROMPTS.items():
        classes = sorted(c for c in df[target].dropna().unique() if c != "Other")   # "Other" can't be described
        W = text_classifier(model, tok, classes, fn, templates, device)
        logits = scale * Xt @ W.T
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        out[f"{target}_pred"] = np.array(classes)[p.argmax(1)]
        out[f"{target}_conf"] = p.max(1).round(4)
    out["colour_family_pred"] = out["baseColour_pred"].map(COLOUR_TO_FAMILY)
    out["colour_family_conf"] = out["baseColour_conf"]   # same decision, so same confidence
    classify_ms = (time.time() - t0) / len(dt) * 1000

    res_dir = ROOT / "evals" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(res_dir / "A-zero-shot-test.csv", index=False)
    metrics = score(dt, out)
    metrics["_timing"] = {"classify_ms_per_image": round(classify_ms, 3), "note": "plus the CLIP image embedding (see scripts/embed.py)"}
    (res_dir / "A-zero-shot-metrics.json").write_text(json.dumps(metrics, indent=1))
    print(pd.DataFrame({k: v for k, v in metrics.items() if not k.startswith("_")}).T.to_string())


if __name__ == "__main__":
    main()
