"""P4-05, approach C: Gemini vision on a fixed 200-photo sample of the test split.

Photos are sent 10 per request (they are tiny), so 200 photos = 20 calls, well inside the free daily quota.
Gemini must pick each tag from the SAME label lists as A and B; anything outside the lists counts as wrong.
It also returns a self-reported confidence (0–1) per tag, which is compared with B's in the eval.

Usage: python scripts/gemini_tagger.py            → main model, fallback if it fails (results in C-gemini*)
       python scripts/gemini_tagger.py --main-only → main model only, no fallback (results in C-gemini-main*)

Needs GEMINI_API_KEY in .env. Saves each batch's answer, so a rerun skips batches already done.
Writes evals/results/C-gemini-sample-ids.csv, evals/results/C-gemini/batch-NN.json, C-gemini-test.csv,
and C-vs-A-B-on-sample.json (all three approaches scored on the same 200 photos).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "evals"))
from labels import COLOUR_TO_FAMILY, load_labels  # noqa: E402
from metrics import score  # noqa: E402

N_SAMPLE, BATCH, SEED = 200, 10, 7
MAIN_MODEL, FALLBACK_MODEL = "gemini-3.6-flash", "gemini-3.1-flash-lite"
TAGS = ["category", "baseColour", "gender", "usage", "season"]
OUT = ROOT / "evals" / "results"

PROMPT = """You tag fashion product photos for an online shop catalogue. Each photo shows ONE product on a plain background.

For EVERY photo, pick exactly one value for each tag FROM THE LISTS BELOW (copy the spelling exactly):
- category: {category}
- baseColour: {baseColour}
- gender: {gender}
- usage: {usage}
- season: {season}

Use "Other" for category only if the product fits none of the listed types.
Also give your confidence (0 to 1) for each tag.

Photos are numbered in the order given. Return ONLY JSON:
{{"items": [{{"n": 1, "category": "...", "baseColour": "...", "gender": "...", "usage": "...", "season": "...",
  "confidence": {{"category": 0.0, "baseColour": 0.0, "gender": 0.0, "usage": 0.0, "season": 0.0}}}}]}}
"""


def call(client, types, model, parts):
    resp = client.models.generate_content(
        model=model, contents=parts,
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"))
    return json.loads(resp.text)


def main():
    main_only = "--main-only" in sys.argv
    name = "C-gemini-main" if main_only else "C-gemini"
    from google import genai
    from google.genai import errors, types

    load_dotenv(ROOT / ".env")
    df = load_labels()
    test = df[df["split"] == "test"]
    sample_path = OUT / "C-gemini-sample-ids.csv"
    if sample_path.exists():
        ids = pd.read_csv(sample_path)["id"].tolist()
    else:
        ids = test.sample(N_SAMPLE, random_state=SEED)["id"].tolist()
        pd.DataFrame({"id": ids}).to_csv(sample_path, index=False)
    lists = {t: ", ".join(sorted(df[t].dropna().unique())) for t in TAGS}
    prompt = PROMPT.format(**lists)

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                          http_options=types.HttpOptions(timeout=120_000))
    (OUT / name).mkdir(parents=True, exist_ok=True)
    for b in range(0, len(ids), BATCH):
        path = OUT / name / f"batch-{b // BATCH:02d}.json"
        if path.exists():
            continue
        chunk = ids[b:b + BATCH]
        parts = [prompt] + [types.Part.from_bytes(data=(ROOT / "data" / "raw" / "images" / f"{i}.jpg").read_bytes(),
                                                  mime_type="image/jpeg") for i in chunk]
        for model in ((MAIN_MODEL,) if main_only else (MAIN_MODEL, FALLBACK_MODEL)):
            t0 = time.time()
            try:
                ans = call(client, types, model, parts)
                break
            except errors.ClientError as e:
                if getattr(e, "code", None) == 429 and model == MAIN_MODEL and not main_only:
                    continue                      # main model's daily quota used up: try the fallback
                raise
            except Exception as e:                # overloaded, timeout, bad JSON → one retry, then fallback
                print(f"  batch {b // BATCH}: {model} failed ({type(e).__name__}), retrying", flush=True)
                time.sleep(15)
                try:
                    ans = call(client, types, model, parts)
                    break
                except Exception:
                    continue
        else:
            print(f"  batch {b // BATCH}: no model answered, stopping (rerun to resume)")
            break
        secs = time.time() - t0
        path.write_text(json.dumps({"ids": chunk, "model": model, "seconds": round(secs, 1), "answer": ans}, indent=1))
        print(f"  batch {b // BATCH}: {model} {secs:.1f} s", flush=True)
        time.sleep(4)                             # stay well under the free per-minute limit

    rows, secs, models = [], [], []
    for path in sorted((OUT / name).glob("batch-*.json")):
        r = json.loads(path.read_text())
        secs.append(r["seconds"]); models.append(r["model"])
        items = {int(it.get("n", k + 1)): it for k, it in enumerate(r["answer"].get("items", []))}
        for k, pid in enumerate(r["ids"]):
            it = items.get(k + 1, {})
            row = {"id": pid}
            for t in TAGS:
                v = it.get(t)
                row[f"{t}_pred"] = v if v in set(df[t].dropna()) or (t == "category" and v == "Other") else None
                row[f"{t}_conf"] = (it.get("confidence") or {}).get(t)
            rows.append(row)
    pred = pd.DataFrame(rows)
    pred["colour_family_pred"] = pred["baseColour_pred"].map(COLOUR_TO_FAMILY)
    pred["colour_family_conf"] = pred["baseColour_conf"]
    pred.to_csv(OUT / f"{name}-test.csv", index=False)

    done = set(pred["id"])
    truth = test[test["id"].isin(done)]
    res = {"n_photos": len(done), "calls": len(secs), "models": pd.Series(models).value_counts().to_dict(),
           "seconds_per_call": round(float(np.mean(secs)), 1) if secs else None,
           "seconds_per_photo": round(float(np.sum(secs)) / max(len(done), 1), 2),
           "invalid_labels": {t: int(pred[f"{t}_pred"].isna().sum()) for t in TAGS}}
    for key, f in [("A", "A-zero-shot-test.csv"), ("B", "B-linear-probe-test.csv")]:
        res[key] = score(truth, pd.read_csv(OUT / f).query("id in @done"))
    res["C"] = score(truth, pred)
    (OUT / f"{name}-vs-A-B-on-sample.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in "ABC"}, indent=1))
    print(pd.DataFrame({k: {t: m["accuracy"] for t, m in res[k].items()} for k in "ABC"}).to_string())


if __name__ == "__main__":
    main()
