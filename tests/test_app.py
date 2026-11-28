"""P4-08 tests: the app's tagger agrees with the eval, the review rule is applied, and the app renders."""
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from tagger import Tagger  # noqa: E402

SAMPLES = ROOT / "app" / "samples"


@pytest.fixture(scope="module")
def tagger():
    return Tagger(device="cpu")


def test_app_matches_eval_on_samples(tagger):
    """Same photos → same tags as evals/results/B-linear-probe-test.csv (eval embedded on GPU in float16)."""
    ev = pd.read_csv(ROOT / "evals" / "results" / "B-linear-probe-test.csv").set_index("id")
    ids = pd.read_csv(SAMPLES / "samples.csv")["id"]
    same, conf_gap = 0, 0.0
    for i in ids:
        r = tagger.tag(Image.open(SAMPLES / f"{i}.jpg"))
        same += r.tags["category"]["value"] == ev.loc[i, "category_pred"]
        conf_gap = max(conf_gap, abs(r.tags["category"]["confidence"] - ev.loc[i, "category_conf"]))
    assert same == len(ids)
    assert conf_gap < 0.05


def test_review_rule(tagger):
    th = tagger.thresholds
    for i in pd.read_csv(SAMPLES / "samples.csv")["id"]:
        r = tagger.tag(Image.open(SAMPLES / f"{i}.jpg"))
        expected = (r.tags["category"]["confidence"] < th["category"]) or \
                   (r.tags["colour_family"]["confidence"] < th["colour_family"])
        assert r.needs_review == expected
        assert r.tags["season"]["check"]                 # season is always flagged
        assert 0 <= r.tags["gender"]["confidence"] <= 1


def test_app_renders_default_sample():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert len(at.dataframe) == 1
    assert len(at.success) + len(at.warning) >= 1
