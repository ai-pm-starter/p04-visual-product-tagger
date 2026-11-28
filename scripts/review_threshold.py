"""P4-07: human-review threshold for approach B.

For each tag, B gives a probability for its chosen value ("confidence"). A tag is auto-accepted when its
confidence is at or above the tag's threshold; otherwise a person checks it. A product goes to review when its
category or colour family isn't accepted (the two tags with a success bar).

Thresholds are CHOSEN on the validation split (the lowest threshold whose accepted tags reach the target
accuracy) and then MEASURED once on the test split, so the numbers aren't tuned to the test set.

Writes evals/results/review-thresholds.json and docs/images/review-curve.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from labels import load_labels  # noqa: E402

TAG = "clip-vitb32"
CORE = ["category", "colour_family"]
OPTIONS = {   # target accuracy of auto-accepted tags
    "looser":       {"category": 0.85, "colour_family": 0.75},
    "meet the bars": {"category": 0.90, "colour_family": 0.80},
    "stricter":     {"category": 0.95, "colour_family": 0.90},
}
GRID = np.round(np.arange(0.20, 0.99, 0.01), 2)


def predict(W, X, tag):
    z = X @ W[f"{tag}__coef"].T + W[f"{tag}__intercept"]
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return W[f"{tag}__classes"][p.argmax(1)], p.max(1)


def main():
    df = load_labels()
    X = np.load(ROOT / "data" / "cache" / f"{TAG}-image.npy").astype(np.float32)
    W = np.load(ROOT / "app" / "models" / "linear_probe.npz")
    data = {}
    for split in ("val", "test"):
        s = (df["split"] == "test" if split == "test" else df["split"] == "val").to_numpy()
        d = {}
        for t in CORE:
            pred, conf = predict(W, X[s], t)
            y = df.loc[s, t].to_numpy()
            d[t] = {"ok": pd_notna(y), "correct": pred == y, "conf": conf}
        data[split] = d

    def stats(split, th):
        d = data[split]
        acc_tags, accepted_all = {}, np.ones(len(d[CORE[0]]["conf"]), bool)
        for t in CORE:
            a = d[t]["conf"] >= th[t]
            accepted_all &= a
            ok = d[t]["ok"] & a
            acc_tags[t] = {"auto_share": round(float(a.mean()), 4),
                           "accuracy_auto": round(float(d[t]["correct"][ok].mean()), 4)}
        both_ok = np.logical_and.reduce([d[t]["correct"] | ~d[t]["ok"] for t in CORE])
        return {"tags": acc_tags, "products_auto": round(float(accepted_all.mean()), 4),
                "products_review": round(float(1 - accepted_all.mean()), 4),
                "auto_products_both_tags_right": round(float(both_ok[accepted_all].mean()), 4)}

    out = {"no review": stats("test", {t: 0.0 for t in CORE})}
    for name, target in OPTIONS.items():
        th = {}
        for t in CORE:
            d = data["val"][t]
            hit = [g for g in GRID if d["correct"][d["ok"] & (d["conf"] >= g)].mean() >= target[t]]
            th[t] = float(hit[0]) if hit else 0.99
        out[name] = {"target": target, "threshold": th, **stats("test", th)}
    (ROOT / "evals" / "results" / "review-thresholds.json").write_text(json.dumps(out, indent=1))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, t in zip(axes, CORE):
        d = data["test"][t]
        share = [(d["conf"] >= g).mean() for g in GRID]
        acc = [d["correct"][d["ok"] & (d["conf"] >= g)].mean() for g in GRID]
        ax.plot(GRID, acc, label="accuracy of auto-accepted tags")
        ax.plot(GRID, share, label="share of products auto-accepted", linestyle="--")
        ax.axhline({"category": 0.9, "colour_family": 0.8}[t], color="grey", linewidth=0.8)
        ax.set_title(f"{t.replace('_', ' ')} (test set)"); ax.set_xlabel("confidence threshold"); ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(ROOT / "docs" / "images" / "review-curve.png", dpi=130)

    for k, v in out.items():
        th = v.get("threshold", {})
        print(f"{k:14s} thresholds {th} | products to review {v['products_review']:.1%} | "
              + " | ".join(f"{t}: auto {v['tags'][t]['auto_share']:.0%} at {v['tags'][t]['accuracy_auto']:.1%}" for t in CORE)
              + f" | auto products with both right {v['auto_products_both_tags_right']:.1%}")


def pd_notna(a):
    import pandas as pd
    return pd.notna(a)


if __name__ == "__main__":
    main()
