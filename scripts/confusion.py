"""P4-06: confusion matrices for approach B (the best) on the full test set → docs/images/.

Category has 71 classes, so the chart shows the 25 most common ones (rows = true, normalised per row).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from labels import load_labels  # noqa: E402

df = load_labels()
pred = pd.read_csv(ROOT / "evals" / "results" / "B-linear-probe-test.csv")
m = df.merge(pred, on="id")


def plot(target, classes, title, path, size):
    ok = m[target].isin(classes)
    cm = confusion_matrix(m.loc[ok, target], m.loc[ok, f"{target}_pred"], labels=classes)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=size)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cmn[i, j] >= 0.05:
                ax.text(j, i, f"{cmn[i, j]:.0%}", ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > 0.5 else "#333")
    ax.set_title(title, fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    off = cm - np.diag(np.diag(cm))
    i, j = np.unravel_index(off.argmax(), off.shape)
    return f"{classes[i]} → {classes[j]} ({off[i, j]})"


top_cat = m["category"].value_counts().head(25).index.tolist()
fam = m["colour_family"].value_counts().index.tolist()
print("category worst pair:", plot("category", top_cat, "B: category, 25 most common types (row %, test set)",
                                   ROOT / "docs" / "images" / "confusion-category.png", (10, 9)))
print("colour worst pair:", plot("colour_family", fam, "B: colour family (row %, test set)",
                                 ROOT / "docs" / "images" / "confusion-colour.png", (7, 6)))
per_cat = (m["category"] == m["category_pred"]).groupby(m["category"]).mean()
n = m["category"].value_counts()
print("weakest common categories:", per_cat[n[n >= 30].index].sort_values().head(6).round(2).to_dict())
