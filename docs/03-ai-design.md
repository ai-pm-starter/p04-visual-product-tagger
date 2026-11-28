# AI design

- **Complexity level:** ML classification. One image in, tags with confidence out. Three approaches compared (A CLIP zero-shot, B CLIP + trained layer, C Gemini vision).
- **Model(s) and why:** A/B: `openai/clip-vit-base-patch32` (open, ~600 MB, runs on a laptop; no data leaves the machine). C: Gemini vision (free tier). Results in `docs/04-evals.md`.
- **Prompt(s):** link to `/prompts`
- **Tools the model can call:**
- **Guardrails:** what it must never do, and how we prevent it
- **Human-in-the-loop:** where a human approves
- **Failure modes:** what happens when it's wrong
- **Privacy:** A and B run fully on the laptop; only C sends images (200 test photos) to Google. The dataset has no people or personal data.
