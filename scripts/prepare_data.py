"""P4-02: clean styles.csv and fix the train / validation / test split → data/labels.csv (committed).

Reads data/raw/styles.csv and data/raw/images/ (downloaded from Kaggle, git-ignored).
- 22 rows have commas inside productDisplayName and break a normal CSV parse; the name is the LAST column,
  so each line is split on the first 9 commas only and those rows are kept.
- Rows without an image file are dropped.
- Split: 70 / 15 / 15, stratified by articleType (rare types go to train only), fixed seed, so every
  approach is evaluated on exactly the same test images.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SEED = 42

lines = (RAW / "styles.csv").read_text().splitlines()
header = lines[0].split(",")
rows = [l.split(",", len(header) - 1) for l in lines[1:]]
df = pd.DataFrame(rows, columns=header)
df["id"] = df["id"].astype(int)
df = df.replace({"": np.nan})
images = {int(p.stem) for p in (RAW / "images").glob("*.jpg")}
df["has_image"] = df["id"].isin(images)
print(f"rows {len(df):,} · without image {(~df.has_image).sum()} (dropped)")
df = df[df.has_image].drop(columns="has_image").copy()

rng = np.random.default_rng(SEED)
df["split"] = "train"
for _, g in df.groupby("articleType"):
    if len(g) < 10:            # too rare to test on: keep for training only
        continue
    idx = rng.permutation(g.index.to_numpy())
    n_test = n_val = int(round(len(idx) * 0.15))
    df.loc[idx[:n_test], "split"] = "test"
    df.loc[idx[n_test:n_test + n_val], "split"] = "val"

cols = ["id", "split", "masterCategory", "subCategory", "articleType", "baseColour", "gender", "season", "usage",
        "year", "productDisplayName"]
df[cols].sort_values("id").to_csv(ROOT / "data" / "labels.csv", index=False)
print(df["split"].value_counts().to_string())
