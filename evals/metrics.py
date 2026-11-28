"""Shared scoring for approaches A, B and C, so every approach is measured the same way."""
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

TARGETS = ["category", "colour_family", "baseColour", "gender", "usage", "season"]
BARS = {"category": 0.90, "colour_family": 0.80}


def score(truth: pd.DataFrame, pred: pd.DataFrame) -> dict:
    """Accuracy and balanced accuracy per target. Rows with a missing true label are skipped.

    `truth` and `pred` share an `id` column; `pred` has `<target>_pred` columns.
    """
    m = truth.merge(pred, on="id")
    out = {}
    for t in TARGETS:
        if f"{t}_pred" not in m:
            continue
        ok = m[t].notna()
        y, yhat = m.loc[ok, t], m.loc[ok, f"{t}_pred"].fillna("")
        out[t] = {"n": int(ok.sum()), "accuracy": round(float((y == yhat).mean()), 4),
                  "balanced_accuracy": round(float(balanced_accuracy_score(y, yhat)), 4),
                  "majority_baseline": round(float(y.value_counts(normalize=True).iloc[0]), 4)}
        if t in BARS:
            out[t]["bar"] = BARS[t]
    return out
