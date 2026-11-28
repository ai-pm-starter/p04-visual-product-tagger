---
title: Visual Product Tagger
emoji: 🏷️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
license: mit
short_description: Fashion photo → tags with confidence + human review
---

# Visual Product Tagger

Upload a fashion product photo and get its **category, colour, gender, usage and season**, each with a confidence. If the model isn't sure about the category or colour, the product goes to **human review**.

CLIP ViT-B/32 + a small layer trained on 31k tagged catalogue products. On 6,644 held-out products: category 87.2%, colour family 73.1%; with the review rule, 81% of products are auto-tagged at 89.7% / 78.6%.

Code, evals and decisions: [github.com/ai-pm-starter/p04-visual-product-tagger](https://github.com/ai-pm-starter/p04-visual-product-tagger)

Sample photos: Fashion Product Images (Small), Kaggle (MIT), shown for demonstration only.
