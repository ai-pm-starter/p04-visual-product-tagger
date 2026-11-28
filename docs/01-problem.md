# Problem statement

PM: Prashant · Drafted Nov 28, 2026 (P4-01)

## User
A **catalogue or content manager at a fashion e-commerce company**. Every week hundreds to thousands of new products arrive from brands and suppliers, each with photos but with missing, wrong or inconsistent attributes.

## Pain
Today someone tags each product photo by hand: category, colour, gender, season, usage ("T-shirt, blue, men, summer, casual").
- **Slow:** at about 30–60 seconds a product, a 2,000-product drop is a few days of manual work, and new products wait to go live.
- **Inconsistent:** different people tag "navy" vs "blue", or "casual" vs "sports". Products with missing or wrong tags don't show up in search and filters, so customers can't find them and they don't sell.

## Why now / why AI
Image models can now recognise clothing type and colour from a photo well, and some need **no training at all** (CLIP matches a photo against tag names it has never been trained on). The open question for a team is not "can AI do it" but **which approach**: a free open model as is, the same model with a small layer trained on our own tagged photos, or a paid AI API. And **when does a human still need to check?**

## v0: what it does
1. **Upload a product photo.**
2. **Get predicted tags:** category, colour, gender, season, usage, each with a confidence score.
3. **Low-confidence products are flagged for human review** instead of going live with a guess.

Built and compared three ways on a public dataset of about 44,000 real fashion product photos with correct tags:
- **A. CLIP zero-shot:** free open model, no training, just the tag names.
- **B. CLIP + a small trained layer** (linear probe): trained on our tagged photos in minutes on a laptop.
- **C. Gemini vision:** AI API, on a sample of 200 photos (free-tier limits).

## Success metrics
| Metric | Target | How measured |
|---|---|---|
| Category accuracy | ≥ 90% | Held-out test set (P4-06). Category = the 70 article types with ≥ 50 products, rest "Other" (PM, Nov 28) |
| Colour accuracy | ≥ 80% | Held-out test set (P4-06). Measured on 14 colour families; exact 46-name accuracy also reported (PM, Nov 28) |
| Speed | < 2 s per image | Timed on the laptop and in the hosted app |
| Human review | A clear % of products below the confidence threshold, and the accuracy of the rest | P4-07 |
| Cost per task | €0 (free tier and open models) | No card on any service; cost per 1,000 products estimated for each approach |

## Out of scope (v0)
- Writing product descriptions or titles.
- Non-fashion products.
- Detecting several products in one photo, or photos of people wearing the products.
- Connecting to a real shop system or PIM.
- Fine-tuning the whole image model (only a small layer on top).
