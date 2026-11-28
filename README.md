# Visual Product Tagger

> For catalogue managers: upload a fashion product photo, get its **category, colour, gender, usage and season** with a confidence for each, and send only the uncertain products to a person.

**Live demo:** [visual-appduct-tagger.streamlit.app](https://visual-appduct-tagger.streamlit.app/) · **PM:** Prashant · **Status:** v0 shipped Nov 28, 2026 (Sprint 4) · **Cost:** €0

![Demo: a watch auto-tagged, a sandal sent to review, a kurta auto-tagged](docs/images/demo.gif)

## The problem
Online shops get thousands of new product photos, and someone tags each one by hand: "T-shirt, blue, men, summer, casual". At 30–60 seconds a product, a 1,000-product drop is 8–17 hours of work, and people tag inconsistently ("navy" vs "blue"). Badly tagged products don't show up in search and filters, so they don't sell. The PM question isn't "can AI do it?" but **which approach (free open model, model trained on our data, or paid AI API), and when does a human still need to check?** Full problem statement: [docs/01-problem.md](docs/01-problem.md).

## What it does
1. **Upload a product photo** (or pick a sample).
2. **Get tags with confidence:** category (70 article types + Other), colour family and exact colour, gender, usage, season.
3. **Auto-tag or human review:** if the model is less than 51% sure of the category or 47% sure of the colour, the product goes to a person, with the reason shown.

## Results
44,441 real catalogue photos ([data card](docs/data-card.md)); every approach tested on the same **6,644 held-out products**. Full eval: [docs/04-evals.md](docs/04-evals.md).

**Three approaches compared:**

| | A. CLIP zero-shot | **B. CLIP + trained layer** | C. Gemini 3.1 Flash Lite |
|---|---|---|---|
| What it is | free open model, no training | same model + a small layer trained on 31k tagged photos | AI API, no training |
| **Category** (bar 90%) | 59.3% | **87.2%** | 76.5%* |
| **Colour family** (bar 80%) | 52.2% | **73.1%** | 74.0%* |
| Gender · Usage · Season | 62 · 50 · 19% | **90 · 91 · 71%** | 88 · 81 · 46%* |
| Speed per photo | 19 ms | **19–117 ms** | 520 ms |
| Cost per 1,000 products | €0 | **€0** (~82 s of CPU) | ~1.1 M tokens; free tier ≈ 200 photos a day |
| Photos leave the company | no | **no** | yes |

\*Gemini on a 200-photo sample (B on the same 200: 84.5% / 76.0%). Gemini 3.6 Flash was out of free quota, so the lighter model ran.

**With the human-review rule (approach B):**

| | Products to a person | Category accuracy | Colour accuracy |
|---|---|---|---|
| No review | 0% | 87.2% | 73.1% |
| **Chosen rule** | **18.6%** | **89.7%** | **78.6%** |

For 1,000 new products: **814 tagged automatically, 186 checked by a person**, about **1.5–3 hours instead of 8–17**. The rule reaches 90% / 80% on the validation photos and lands just under on the test photos, so the bars are **close but not quite met**; a weekly spot-check is recommended.

| Metric | Target | Result |
|---|---|---|
| Category accuracy | ≥ 90% | 87.2% all · 89.7% auto-tagged ✗ (close) |
| Colour accuracy | ≥ 80% | 73.1% all · 78.6% auto-tagged ✗ (close) |
| Speed | < 2 s per image | **85–117 ms** live ✓ |
| Human review share | clear % | **18.6%** ✓ |
| Cost | €0 | **€0** ✓ |

## How it works
```mermaid
flowchart LR
  P[Product photo] --> C[CLIP image model<br/>frozen, 512-number embedding]
  C --> L[Small trained layer per tag<br/>0.29 MB, logistic regression]
  L --> T[Tags + confidence]
  T --> R{Category ≥ 51%<br/>and colour ≥ 47%?}
  R -- yes --> A[Auto-tag]
  R -- no --> H[Human review]
```
- **CLIP** turns a photo into a 512-number "fingerprint" of what it shows. It runs on a CPU; only its image half is loaded (~670 MB of memory in the app).
- **A small layer per tag** (logistic regression) is trained on 31k tagged catalogue photos in about 2.5 minutes. It learns this catalogue's own lines (Kurta vs Kurti) and how common each tag is.
- **Confidence is meaningful:** the more sure the layer is, the more often it's right, which is what makes the review rule work ([curve](docs/images/review-curve.png)).

| Auto-tagged | Sent to review |
|---|---|
| ![Auto-tag](docs/images/app-auto-tag.png) | ![Review](docs/images/app-review.png) |

## Key product decisions
- **Train a small layer on our own data instead of using an AI API** ([ADR-001](docs/decisions/ADR-001-trained-layer-vs-api.md)): more accurate on every tag, ~25× faster, €0 per photo, and photos stay in-house. An API is kept for product types we have no examples of yet.
- **Human review below a confidence threshold, chosen by the PM:** "meet the bars" (18.6% to review) over "stricter" (55.7% to review), because the stricter rule would remove most of the time saved.
- **Measure what matters to shoppers:** category = the 70 article types with ≥ 50 products; colour = 14 colour families (exact names reported too).
- **Keep season, report it honestly:** it's mostly a catalogue convention, not visible in a photo, so it's always flagged for a check.
- **Hosting:** Hugging Face now charges for app Spaces (402), so the demo runs on Streamlit Community Cloud with a slimmed-down model ([details](docs/03-ai-design.md)).

## Limitations and what's next
- **Just under the bars** (89.7% / 78.6% on auto-tagged test products). Biggest lever: **photo size**. These are 60 × 80 px thumbnails; real shop photos are far larger, which should help colour shades and look-alike types.
- **Weak spots:** Tunics, Flats and Kurtis; Grey, Beige and multi-coloured products.
- **Can't predict product types it has never seen:** new types need examples and a 2-minute retrain.
- **Indian-market catalogue, 2007–2019:** a Western shop will have a different mix of products.
- **Next:** test with full-size photos (25 GB dataset); rerun Gemini 3.6 Flash; retrain monthly and track accuracy on a weekly reviewed sample.

## Built with
Python 3.13 · PyTorch · Hugging Face Transformers (CLIP ViT-B/32) · scikit-learn · Streamlit · Google Gemini (free tier, comparison only) · [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) (Kaggle, MIT; photos not republished except 8 demo samples) · Streamlit Community Cloud

## Run locally
```bash
git clone https://github.com/ai-pm-starter/p04-visual-product-tagger.git
cd p04-visual-product-tagger
pip install -r requirements-dev.txt
streamlit run app/app.py           # opens http://localhost:8501; downloads CLIP (~600 MB) the first time
python -m pytest -q                # 3 tests: app matches the eval, review rule, app renders
```

**Rebuild the evals (optional):** needs a free Kaggle token in `~/.kaggle/` (and a Gemini key in `.env` for approach C):
```bash
kaggle datasets download paramaggarwal/fashion-product-images-small -p data/raw --unzip
python scripts/prepare_data.py     # labels + fixed split
python scripts/embed.py            # CLIP embeddings, ~14 min on an M1
python scripts/zero_shot.py        # approach A
python scripts/linear_probe.py     # approach B
python scripts/gemini_tagger.py    # approach C (200 photos, 20 calls)
python scripts/review_threshold.py # review rule
```
