# LinkedIn post draft (P4-10)

Draft for the PM to edit and publish. Attach `docs/images/demo.gif`.

---

Someone at every online shop tags product photos by hand: "T-shirt, blue, men, summer, casual". 1,000 products is a full working day or two.

For project 4 of my AI PM portfolio I built a tagger, and compared three ways to do it on 44,000 real catalogue photos:

🆓 A free open model (CLIP), no training: 59% right on category
🧠 The same model plus a small layer trained on our tagged photos: 87%
☁️ An AI API (Gemini Flash Lite), no training: 77%

The small trained layer won on every tag. It's also about 25× faster and costs €0 per photo, and the photos never leave the company. The model file is 0.3 MB.

The PM question isn't just "which model?", it's "when does a person still check?" The model gives a confidence for each tag, so I set a review rule: below 51% sure of the category or 47% of the colour, a person checks it.
→ 81% of products are tagged automatically, about 90% right on category
→ 19% go to a person
→ 1,000 products take about 2 hours instead of 8–17

Honest result: it lands just under my targets (89.7% vs 90% on category, 78.6% vs 80% on colour). The training photos are 60×80-pixel thumbnails, so full-size photos are the next experiment.

Live demo (€0): https://visual-appduct-tagger.streamlit.app/
Code, evals and decisions: https://github.com/ai-pm-starter/p04-visual-product-tagger

#ProductManagement #AI #MachineLearning #Ecommerce
