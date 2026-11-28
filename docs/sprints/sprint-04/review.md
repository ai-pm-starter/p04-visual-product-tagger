# Sprint 4 review: Visual Product Tagger v0

**Dates:** Nov 28, 2026 (planned to Dec 13) · **PM:** Prashant · **Demo:** https://visual-appduct-tagger.streamlit.app/

## Goal
Tag fashion product photos automatically with confidence, compare a free open model, a model trained on our data and an AI API, and decide when a human still needs to check.

## Shipped
| Issue | What |
|---|---|
| P4-01 | Problem statement and success metrics |
| P4-02 | 44,441 photos, labels, fixed split, data card; PM decided the category, colour and season targets |
| P4-03 | A: CLIP zero-shot (59% / 52%) |
| P4-04 | B: CLIP + trained layer (87% / 73%), 0.29 MB |
| P4-05 | C: Gemini 3.1 Flash Lite on 200 photos (77% / 74%) |
| P4-06 | Confusion matrices, speed, cost per 1,000, recommendation + ADR-001 |
| P4-07 | Review rule chosen by the PM: 18.6% to a person, 89.7% / 78.6% on the rest |
| P4-08 | Streamlit app; matches the eval on all samples |
| P4-09 | Live on Streamlit Cloud (Hugging Face now charges for app Spaces) |
| P4-10 | README, demo GIF, this review, retro, LinkedIn draft |

## Results vs success metrics
| Metric | Target | Result |
|---|---|---|
| Category accuracy | ≥ 90% | 87.2% all · 89.7% auto-tagged ✗ (close) |
| Colour accuracy | ≥ 80% | 73.1% all · 78.6% auto-tagged ✗ (close) |
| Speed | < 2 s | 85–117 ms live ✓ |
| Human review share | clear % | 18.6% ✓ |
| Cost | €0 | €0 ✓ |

## Demo script (2 min)
1. Open the live app: the Fossil watch → all tags right, **auto-tag**.
2. The silver sandal → category right, but colour only 33% sure → **needs review**, with the reason.
3. "How accurate is it?": 87% / 73% overall; with the rule, 81% of products auto-tagged at 89.7% / 78.6%.
4. The comparison: the small trained layer beats Gemini on every tag, 25× faster, €0, photos stay in-house.
