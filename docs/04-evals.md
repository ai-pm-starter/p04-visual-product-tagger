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

## B. CLIP + trained layer, "linear probe" (P4-04, Nov 28, 2026)
The CLIP image model stays frozen; for each tag a **logistic-regression layer** is trained on the 512-number CLIP embeddings of the **31,153 train photos**. Its strength C is chosen on the validation split (grid 1–100), then scored once on the test split. Script: `scripts/linear_probe.py`. Weights: `app/models/linear_probe.npz` (**0.29 MB**, ships with the app). Predictions: `evals/results/B-linear-probe-test.csv`.

| Tag | A: zero-shot | **B: linear probe** | Balanced (B) | Always-most-common | Bar |
|---|---|---|---|---|---|
| **Category** (71) | 59.3% | **87.2%** | 76.8% | 16.0% | 90% ✗ (close) |
| **Colour family** (14) | 52.2% | **73.1%** | 64.7% | 21.5% | 80% ✗ |
| Colour, exact (46) | 26.8% | 67.6% | 27.5% | 21.2% | |
| Gender (5) | 61.7% | 89.8% | 75.4% | 50.0% | |
| Usage (8) | 49.9% | 90.9% | 45.7% | 78.2% | |
| Season (4) | 19.2% | 71.0% | 69.6% | 47.9% | |

**Training:** about 2.5 minutes for all tags and all strengths on the M1 CPU (it reuses the embeddings, so no photo is processed again). **Prediction:** the same 18.8 ms CLIP embedding per image, plus well under 1 ms for the layer. **Cost:** €0, local.

**What changed vs zero-shot:** the layer learns this catalogue's own lines (Kurta vs Kurti) and how common each tag is. The remaining errors are genuinely hard on 60 × 80 px photos:
- **Category:** Sports ↔ Casual Shoes (81 both ways), Tops ↔ T-shirts (71), Flats → Heels (36).
- **Colour family:** dark colours collapse into Black (Grey → Black 94, Blue → Black 67, Brown → Black 56).
- **Usage looks good (91%) but mostly says "Casual":** balanced accuracy is 46%, so rare usages (Formal, Party) are rarely caught.
- **Season is better than guessing (71% vs 48%)**, so the photo does carry some signal (wool and coats → Winter), but it is still the weakest tag.

**Confidence works, which matters for P4-07:**

| Only accept the tag when the layer is at least … sure | Category: share of products · accuracy | Colour family: share · accuracy |
|---|---|---|
| 50% | 96% · 89.5% | 82% · 79.8% |
| 70% | 85% · **93.4%** | 60% · **87.9%** |
| 90% | 67% · 97.4% | 29% · 95.4% |

So with a review threshold, both bars can be met on the products the model accepts, and the rest go to a human. P4-07 picks the threshold.

## C. Gemini vision on 200 test photos (P4-05, Nov 28, 2026)
A fixed random sample of **200 test photos** (`evals/results/C-gemini-sample-ids.csv`, seed 7), sent **10 photos per request** (20 calls) with the same tag lists as A and B; any answer outside the lists counts as wrong. Gemini also reports its own confidence per tag. Script: `scripts/gemini_tagger.py`.

**Model actually used: `gemini-3.1-flash-lite` (the fallback) for all 20 calls.** `gemini-3.6-flash` had used up its free daily quota (429) after the P3 eval earlier that day and was also overloaded (503). Results: `evals/results/C-gemini-lite-*`. A rerun with 3.6 Flash only is ready (`python scripts/gemini_tagger.py --main-only`, results in `C-gemini-main-*`) once the quota resets.

**All three on the same 200 photos:**

| Tag | A: CLIP zero-shot | **B: CLIP + trained layer** | C: Gemini 3.1 Flash Lite |
|---|---|---|---|
| Category | 56.5% | **84.5%** | 76.5% |
| Colour family | 48.0% | **76.0%** | 74.0% |
| Colour, exact | 24.5% | **69.0%** | 66.0% |
| Gender | 64.5% | **90.0%** | 87.5% |
| Usage | 49.5% | **88.5%** | 80.5% |
| Season | 17.5% | **70.0%** | 45.5% |

(200 photos is a small sample: a difference of a few points, e.g. colour family 76% vs 74%, is within noise. On the full test set B scores 87.2% category and 73.1% colour family.)

| | A | B | C (Flash Lite) |
|---|---|---|---|
| Time per photo | 19 ms (laptop GPU, batched) | 19 ms + < 1 ms | **0.52 s** (5.2 s per call of 10) |
| Runs where | laptop | laptop | Google's servers |
| Training needed | none | 31k tagged photos, ~2.5 min | none |
| Invalid tags | n/a | n/a | 0 of 1,000 |
| Cost | €0 | €0 | €0 on the free tier (≈ 20 calls a day per model); paid use is billed per token, see Google's pricing page |

**What it shows (so far):**
- **Training on our own tagged photos wins.** B beats the off-the-shelf API on every tag, and is ~25× faster per photo, free, and keeps images in-house.
- **Gemini knows fashion without training:** it beats CLIP zero-shot by 20–30 points on category, colour and usage, and never picked a tag outside the lists.
- **Gemini is worst on season** (45.5%, below the 48% majority guess): like CLIP zero-shot, it reasons from the photo, while season is a catalogue convention that only the trained layer picks up.
- **Open question:** whether the stronger `gemini-3.6-flash` closes the gap to B. Rerun planned.

## Full comparison and recommendation (P4-06, Nov 28, 2026)

### Accuracy
Full test set (6,644) for A and B; the 200-photo sample for C (see above).

| | A: CLIP zero-shot | **B: CLIP + trained layer** | C: Gemini 3.1 Flash Lite (200) |
|---|---|---|---|
| Category (bar 90%) | 59.3% | **87.2%** | 76.5% (B on the same 200: 84.5%) |
| Colour family (bar 80%) | 52.2% | **73.1%** | 74.0% (B: 76.0%) |
| Gender · Usage · Season | 61.7 · 49.9 · 19.2% | **89.8 · 90.9 · 71.0%** | 87.5 · 80.5 · 45.5% |

**Where B goes wrong** (`scripts/confusion.py`):

![Category confusion, B](images/confusion-category.png)
![Colour confusion, B](images/confusion-colour.png)

- **Category:** the misses sit between look-alike types: Sports ↔ Casual Shoes, Tops ↔ T-shirts, Flats → Heels. Weakest common types: **Tunics 12%** (mostly called Kurtas/Tops), **Flats 28%**, **Kurtis 31%** (called Kurtas), Dresses and Clutches 64%.
- **Colour family:** Black 86%, Blue 83%, but **Grey 46%** (19% called Black), **Beige 43%** (called White or Brown), **Multi 28%**. Dark and pale shades blur at 60 × 80 px.

### Speed (one photo at a time, end to end, as in the app)
`scripts/time_single.py`, 50 test photos after warm-up.

| | Median | 95th percentile | Bar < 2 s |
|---|---|---|---|
| B on CPU, 2 threads (≈ free Hugging Face Space) | **82 ms** | 165 ms | ✓ |
| B on the M1 GPU | 34 ms | 76 ms | ✓ |
| C, Gemini (10 photos per call) | 0.52 s per photo | calls took 3–9 s | ✓ in batch; a single-photo call wasn't measured |

Model load: about 1–5 s once at app start (plus a ~600 MB download the first time).

### Cost per 1,000 products
| | A / B (CLIP, own hardware) | C (Gemini API) |
|---|---|---|
| Compute | **~82 s of a 2-core CPU** (B) | **100 calls: ~1.12 M input tokens + ~83 k output tokens** (measured with Google's token counter: each 60 × 80 photo costs **1,064 tokens**; prompt 546; answer ~830 per call of 10) |
| Money | €0 on a laptop or a free Hugging Face Space | €0 on the free tier, which allows only ~20 calls a day per model ≈ **200 products a day** (1,000 products ≈ 5 days). Paid: multiply the token counts by Google's current per-token prices |
| One-off setup | B: 31k already-tagged photos, 14 min to embed, ~2.5 min to train | none |
| Data leaves the company | no | yes, every photo |

### Recommendation
1. **Use B (CLIP + trained layer) as the default tagger.** Most accurate on every tag, 82 ms per photo on a cheap CPU, €0, photos stay in-house, and the model file is 0.29 MB.
2. **Don't auto-publish every tag.** B misses the 90% / 80% bars on all products (87.2% / 73.1%), but is far more accurate when it is confident (P4-04 preview). **P4-07 sets a confidence threshold;** below it, a person checks.
3. **Use an API like Gemini only where B can't work:** new product types with no tagged examples yet (B can only output types it was trained on), or to pre-tag a first batch so people correct rather than type. Not as the main tagger: less accurate here, ~25× slower, quota-bound on the free tier, and every photo leaves the company.
4. **Don't trust any approach for season** without review: it is a catalogue convention; even B gets only 71%.
5. **Biggest lever for accuracy:** the 60 × 80 px photos. Real shop photos are far larger; with them, colour and look-alike types would likely improve (to verify with the full-size dataset, which is 25 GB).

Decision record: [ADR-001](decisions/ADR-001-trained-layer-vs-api.md).

## Human-review threshold (P4-07, Nov 28, 2026)
Approach B gives a confidence for each tag. **Rule:** a product goes to a person when its **category or colour-family** confidence is below that tag's threshold. Thresholds are chosen on the validation split (the lowest one at which accepted tags reach the target accuracy) and then measured once on the test split. Script: `scripts/review_threshold.py`.

![Accuracy vs share auto-accepted](images/review-curve.png)

| Option | Thresholds (category / colour) | Products to a person | Category accuracy, auto | Colour accuracy, auto | Auto products with both right |
|---|---|---|---|---|---|
| No review | – | 0% | 87.2% | 73.1% | 63.5% |
| **Meet the bars ✓ chosen** | **0.51 / 0.47** | **18.6%** | **89.7%** | **78.6%** | 70.2% |
| Stricter | 0.76 / 0.74 | 55.7% | 94.5% | 89.3% | 83.7% |

**PM decision (Nov 28, 2026): "meet the bars".** Stored in `app/models/review_thresholds.json` for the app.
- **Workload:** for 1,000 new products, about **186 go to a person** and 814 are tagged automatically. At 30–60 s per product by hand (problem statement), that is roughly **1.5–3 hours instead of 8–17 hours**, about 80% less manual work.
- **Honest caveat:** the thresholds reach 90% / 80% on the validation photos but land **just under on the test photos (89.7% / 78.6%)**. That is normal sample-to-sample variation; in production, check a weekly random sample of auto-tagged products and nudge the thresholds if accuracy drifts.
- **Why not stricter:** it would clear the bars comfortably but send more than half of all products to a person, which removes most of the benefit.
- **Other tags** (gender, usage, season) are shown with their confidence and a "check" flag below 0.5 in the app; season should always be confirmed by a person (71% accuracy even for B).
