"""Visual Product Tagger (P4-08): product photo → tags with confidence → auto-accept or human review.

Run: streamlit run app/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
from labels import COLOUR_TO_FAMILY  # noqa: E402
from tagger import CORE, Tagger  # noqa: E402

SAMPLES = APP / "samples"
LABEL = {"category": "Category", "colour_family": "Colour family", "baseColour": "Colour (exact)",
         "gender": "Gender", "usage": "Usage", "season": "Season"}
TRUE_COL = {"category": "articleType", "baseColour": "baseColour", "gender": "gender", "usage": "usage",
            "season": "season"}

st.set_page_config(page_title="Visual Product Tagger", page_icon="🏷️", layout="wide")


@st.cache_resource(show_spinner="Loading the image model (first time only)…")
def tagger() -> Tagger:
    t = Tagger(device="cpu")
    t.tag(Image.new("RGB", (60, 80), "white"))   # warm-up, so the time shown for real photos is realistic
    return t


@st.cache_data
def samples() -> pd.DataFrame:
    return pd.read_csv(SAMPLES / "samples.csv")


st.title("🏷️ Visual Product Tagger")
st.markdown("Upload a fashion product photo: the model suggests **category, colour, gender, usage and season**, each "
            "with a confidence. If it isn't sure about the category or colour, the product goes to **human review**.")

s = samples()
with st.sidebar:
    st.header("Photo")
    upload = st.file_uploader("Upload a product photo", type=["jpg", "jpeg", "png", "webp"])
    names = {f"{r.productDisplayName}": r.id for r in s.itertuples()}
    pick = st.radio("…or pick a sample", list(names), index=None if upload else 0, disabled=upload is not None)
    t = tagger()
    st.caption(f"Model: CLIP ViT-B/32 + a small layer trained on 31k tagged products (approach B). "
               f"Review rule: category < {t.thresholds['category']:.0%} or colour < {t.thresholds['colour_family']:.0%} "
               "confidence → a person checks it.")
    st.caption("Sample photos: Fashion Product Images (Small), Kaggle (MIT), shown for demonstration only.")

if upload is not None:
    img, truth = Image.open(upload), None
    st.info("Note: the model was trained on small catalogue thumbnails (60 × 80 px, product on a plain background). "
            "Photos with people, scenes or several products will be less accurate.")
elif pick:
    pid = names[pick]
    img, truth = Image.open(SAMPLES / f"{pid}.jpg"), s[s["id"] == pid].iloc[0]
else:
    st.stop()

res = t.tag(img)
left, right = st.columns([1, 2])
with left:
    st.image(img.convert("RGB").resize((img.width * 3, img.height * 3)), caption="Photo", use_container_width=True)
with right:
    if res.needs_review:
        st.warning("**Needs human review:** " + "; ".join(res.reasons) + ".")
    else:
        st.success("**Auto-tag:** category and colour are both above the review thresholds.")
    rows = []
    for tag, v in res.tags.items():
        row = {"Tag": LABEL[tag], "Suggested": v["value"]}
        if truth is not None:
            true = truth.get(TRUE_COL.get(tag, ""), None) if tag != "colour_family" else \
                COLOUR_TO_FAMILY.get(truth.get("baseColour"))
            row["Catalogue tag"] = "" if true is None or pd.isna(true) else str(true)
        row.update({"Confidence": v["confidence"],
                    "Status": ("⚠️ review" if tag in CORE else "check") if v["check"] else "✓ auto",
                    "Other options": ", ".join(f"{c} {p:.0%}" for c, p in v["top3"][1:])})
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={"Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1,
                                                                             format="percent")})
    st.caption(f"Tagged in {res.ms:.0f} ms on CPU. Season is always marked 'check': it is a catalogue convention and "
               "mostly not visible in a photo (71% accuracy).")

with st.expander("How accurate is it?"):
    st.markdown("""
On 6,644 held-out test products:

| | Category | Colour family |
|---|---|---|
| All products, no review | 87.2% | 73.1% |
| Auto-tagged products with this review rule (81.4% of products) | 89.7% | 78.6% |

The other 18.6% go to a person. Compared with an off-the-shelf CLIP (59% / 52%) and Gemini 3.1 Flash Lite (77% / 74% on 200 photos),
this small trained layer is the most accurate, runs on a CPU in under 0.2 s, and costs nothing per photo.
""")
