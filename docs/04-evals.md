# Evals

## Eval set
Fixed test split from `data/labels.csv` (P4-02): **6,644 products**, stratified by article type, never used for training. Gemini (C) runs on a fixed 200-image sample of it. Scoring is shared (`evals/metrics.py`): accuracy, balanced accuracy (each class counts equally, so the 78% "Casual" majority can't flatter a model), and the majority baseline (always guess the most common tag).

Targets (PM, Nov 28): **category** = the 70 article types with ≥ 50 products, rest "Other"; **colour** = 14 colour families (exact 46 names also reported); gender, usage, season as labelled.

## Metrics and pass bar
| Metric | Pass bar |
|---|---|
| Category accuracy | ≥ 90% |
| Colour-family accuracy | ≥ 80% |
| Speed | < 2 s per image |
| Cost | €0 |

## A. CLIP zero-shot (P4-03, Nov 28, 2026)
`openai/clip-vit-base-patch32`, run locally on the M1 GPU. **No training:** each photo is compared with 3 text wordings per tag ("a product photo of a t-shirt", …) and gets the closest one. Scripts: `scripts/embed.py` (image embeddings, once), `scripts/zero_shot.py`. Predictions: `evals/results/A-zero-shot-test.csv`.

| Tag | Accuracy | Balanced | Always-most-common | Bar |
|---|---|---|---|---|
| **Category** (71) | **59.3%** | 53.8% | 16.0% | 90% ✗ |
| **Colour family** (14) | **52.2%** | 53.9% | 21.5% | 80% ✗ |
| Colour, exact (46) | 26.8% | 31.6% | 21.2% | |
| Gender (5) | 61.7% | 56.8% | 50.0% | |
| Usage (8) | 49.9% | 53.2% | **78.2%** | |
| Season (4) | 19.2% | 24.2% | **47.9%** | |

**Speed:** 18.8 ms per image to embed (batched on the M1 GPU; 44,441 photos in 14 min), plus well under 1 ms to compare with the tag texts. **Cost:** €0, and no image leaves the laptop.

**Where it goes wrong:**
- **Near-identical article types:** Kurtas → Kurtis (207), Heels → Sandals (130), Casual Shoes → Sports Shoes (115), Shirts → Kurtas (91). CLIP knows what a shoe is, but not this catalogue's line between "casual" and "sports" shoes.
- **Colour on tiny photos:** Black → Blue (346) and → Grey (207), White → Beige. At 60 × 80 px, dark navy and black look alike.
- **Usage and season do worse than guessing "Casual" / "Summer".** CLIP spreads predictions across Smart Casual, Ethnic, Formal, Party, Travel, while 78% of products are Casual. Zero-shot has no idea how common each tag is in this catalogue.
- **Gender:** Men → Boys (1,029): from a product photo alone, "men's" and "boys'" clothes look alike.

**Takeaway:** zero-shot is a useful free starting point (3–4× better than guessing on category and colour) but **far from the bars**. It knows general concepts, not this catalogue's own definitions and tag frequencies. That is exactly what approach B (a small layer trained on our tagged photos) should fix.
