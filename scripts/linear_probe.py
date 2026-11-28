"""P4-04, approach B: CLIP + a small trained layer (linear probe).

The CLIP image model stays frozen. For each tag, a logistic-regression layer is trained on the 512-number
CLIP embeddings of the train split. Its strength (C) is picked on the validation split, then it is scored
once on the test split. Confidence = the layer's predicted probability for the chosen tag.

Writes:
- app/models/linear_probe.npz: weights for all tags (small, shipped with the app)
- evals/results/B-linear-probe-test.csv and B-linear-probe-metrics.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "evals"))
from labels import COLOUR_TO_FAMILY, load_labels  # noqa: E402
from metrics import score  # noqa: E402

TAG = "clip-vitb32"
TRAIN_TARGETS = ["category", "baseColour", "colour_family", "gender", "usage", "season"]
C_GRID = [1.0, 3.0, 10.0, 30.0, 100.0]


def main():
    df = load_labels()
    X = np.load(ROOT / "data" / "cache" / f"{TAG}-image.npy").astype(np.float32)
    assert (np.load(ROOT / "data" / "cache" / f"{TAG}-ids.npy") == df["id"].to_numpy()).all()
    split = df["split"].to_numpy()
    test_ids = df.loc[split == "test", "id"].reset_index(drop=True)
    out = pd.DataFrame({"id": test_ids})
    weights, report = {}, {}
    for t in TRAIN_TARGETS:
        y = df[t].to_numpy()
        ok = pd.notna(y)
        tr, va, te = ok & (split == "train"), ok & (split == "val"), split == "test"
        best = None
        t0 = time.time()
        for C in C_GRID:
            clf = LogisticRegression(C=C, max_iter=2000).fit(X[tr], y[tr])
            acc = (clf.predict(X[va]) == y[va]).mean()
            if best is None or acc > best[0]:
                best = (acc, C, clf)
        acc_val, C, clf = best
        p = clf.predict_proba(X[te])
        out[f"{t}_pred"] = clf.classes_[p.argmax(1)]
        out[f"{t}_conf"] = p.max(1).round(4)
        weights[f"{t}__coef"], weights[f"{t}__intercept"] = clf.coef_.astype(np.float32), clf.intercept_.astype(np.float32)
        weights[f"{t}__classes"] = clf.classes_.astype(str)
        report[t] = {"C": C, "val_accuracy": round(float(acc_val), 4), "train_seconds_all_C": round(time.time() - t0, 1)}
        print(f"{t}: C={C}, val acc {acc_val:.3f}, {report[t]['train_seconds_all_C']} s")
    # Colour family two ways: trained directly, or mapped from the exact-colour layer. Keep the better on val.
    out["colour_family_from_exact"] = out["baseColour_pred"].map(COLOUR_TO_FAMILY)

    (ROOT / "app" / "models").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / "app" / "models" / "linear_probe.npz", **weights)
    res = ROOT / "evals" / "results"
    out.to_csv(res / "B-linear-probe-test.csv", index=False)
    truth = df[split == "test"].reset_index(drop=True)
    metrics = score(truth, out)
    fam_from_exact = (truth["colour_family"] == out["colour_family_from_exact"])[truth["colour_family"].notna()].mean()
    metrics["_notes"] = {"tuning": report, "colour_family_mapped_from_exact_accuracy": round(float(fam_from_exact), 4)}
    (res / "B-linear-probe-metrics.json").write_text(json.dumps(metrics, indent=1))
    print(pd.DataFrame({k: v for k, v in metrics.items() if not k.startswith("_")}).T.to_string())
    print("colour family via exact-colour layer:", round(float(fam_from_exact), 4))
    print("model file:", round((ROOT / "app" / "models" / "linear_probe.npz").stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
