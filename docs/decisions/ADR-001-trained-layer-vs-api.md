# ADR-001: Tag products with a small trained layer on CLIP, not an AI API

- **Date:** Nov 28, 2026 (P4-06)
- **Status:** accepted
- **Decider:** Prashant (PM)

## Context
A fashion shop wants product photos tagged automatically (category, colour, gender, usage, season) with a confidence score, so people only check the uncertain ones. The team can (A) use a free open image model as is, (B) train a small layer on top of it with the shop's already-tagged products, or (C) send photos to a paid AI API. All three were built and measured on the same data (`docs/04-evals.md`).

## Options considered
| | A. CLIP zero-shot | B. CLIP + trained layer | C. Gemini API |
|---|---|---|---|
| Category / colour family | 59% / 52% | **87% / 73%** | 77% / 74% (200 photos, Flash Lite) |
| Speed per photo | ~82 ms CPU | **~82 ms CPU** | ~0.5 s batched |
| Cost per 1,000 | €0 | **€0** (own CPU) | ~1.1 M tokens; free tier ≈ 200 photos a day |
| Needs tagged data | no | **yes** (31k here) | no |
| Photos leave the company | no | **no** | yes |
| New product types | yes (just add a name) | **no** (retrain) | yes |
| Confidence you can use | weak | **well calibrated** | self-reported by the model |

## Decision
**B, a logistic-regression layer per tag on frozen CLIP embeddings,** as the default tagger, with a confidence threshold that sends uncertain products to a person (P4-07). Keep an API (C) as an optional helper for product types the layer has never seen.

## Consequences
**Easier**
- Runs anywhere, even on a free CPU host, at 82 ms per photo; the model is 0.29 MB on top of CLIP.
- No per-photo cost, no quota, no product photos sent to a third party.
- Retraining is cheap (minutes), so it can follow the catalogue as it changes.

**Harder**
- **Needs a tagged history.** A shop without one has to tag a starting set by hand (or with an API) first.
- **Can't predict types it hasn't seen.** New categories need examples and a retrain.
- **Still below the bars on all products** (87% / 73%): it relies on human review of low-confidence tags.

## When to revisit
- If the full-size photos (not 60 × 80 px) lift B above both bars without review, simplify the review step.
- If a stronger API model (e.g. Gemini 3.6 Flash, not yet tested here) beats B clearly, or the shop has no tagged history.
