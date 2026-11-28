# AI design

- **Complexity level:** ML classification. One image in, tags with confidence out. Three approaches compared (A CLIP zero-shot, B CLIP + trained layer, C Gemini vision).
- **Model(s) and why:** A/B: `openai/clip-vit-base-patch32` (open, ~600 MB, runs on a laptop; no data leaves the machine). C: Gemini vision (free tier). Results in `docs/04-evals.md`.
- **Prompt(s):** link to `/prompts`
- **Tools the model can call:**
- **Guardrails:** what it must never do, and how we prevent it
- **Human-in-the-loop:** where a human approves
- **Failure modes:** what happens when it's wrong
- **Privacy:** A and B run fully on the laptop; only C sends images (200 test photos) to Google. The dataset has no people or personal data.

## App (P4-08)
`app/app.py` (Streamlit) on top of `app/tagger.py`, which runs exactly the eval's approach B: CLIP ViT-B/32 embedding on CPU → the trained layers in `app/models/linear_probe.npz` → the review rule in `app/models/review_thresholds.json`.

- **Input:** upload a photo, or pick one of 8 sample products from the test split (`app/samples/`, credited; shown for demonstration only).
- **Output:** a verdict (**Auto-tag** or **Needs human review**, with the reason), then a table per tag: suggested value, the catalogue's tag for samples, confidence bar, status (✓ auto / ⚠️ review / check), and the next two options.
- **Rule:** category < 51% or colour family < 47% confidence → review (PM, P4-07). Other tags get "check" below 50%; season is always "check".
- **Uploads:** a note warns that the model learned from 60 × 80 px catalogue thumbnails, so photos with people or scenes will be less accurate.
- **Speed:** ~80 ms per photo in a standalone CPU test; 0.1–0.9 s inside the local Streamlit app (shared CPU). The model is warmed up at start-up.
- **Tests** (`tests/test_app.py`, 3 passing): the app's tags match the eval's for all 8 samples (category identical, confidence within 5 points); the review rule is applied as chosen; the app renders.

## Hosting (P4-09)
**Hugging Face Spaces didn't work on a free account (Nov 28, 2026).** Creating a Docker Space returned **402 Payment Required**: Docker and Gradio Spaces on the free CPU now need a PRO subscription (personal account) or a Team/Enterprise plan (organisation). Only static Spaces are free. The kit rule is no card anywhere, so no Space was created.

What was verified before that: the Space's Docker image (`space/Dockerfile`, CPU-only PyTorch, CLIP baked in) builds and runs locally, and tags the samples exactly like the eval. `scripts/deploy_space.sh` works with the current `hf` CLI (`hf repos create`), for anyone with a paid plan.

**Instead: Streamlit Community Cloud** (free, no card), like P3. Changes for its free tier (about 1–2.7 GB RAM):
- `app/tagger.py` loads **only CLIP's image half** (`CLIPVisionModelWithProjection`): same embeddings (tests still match the eval on all 8 samples), and the whole app peaks at **~670 MB** of memory.
- `requirements.txt` installs **CPU-only PyTorch** (`torch==2.15.0+cpu` from PyTorch's CPU index); checked that it resolves on Linux / Python 3.12 with no GPU packages. Laptop setup moved to `requirements-dev.txt`.

**Live (Nov 28, 2026):** https://visual-appduct-tagger.streamlit.app/ (Streamlit Community Cloud, Python 3.12, no secrets). Checked: opens without signing in; samples tag exactly as locally (silver sandal → review on colour; Lotto navy shoes → auto-tag, all tags right); **85–117 ms per photo** on Streamlit's CPU.
