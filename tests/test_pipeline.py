"""
Live end-to-end tests against the deployed AWS pipeline (run by GitHub Actions after deployment).
Skipped automatically when no AWS credentials are available.
Checks every stage's output in S3, the Glue run, and the REST API with valid, batch and invalid requests,
and writes the measured results to results/api_test.json.
"""
import csv
import io
import json
import os
import statistics
import sys
import time
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "outputs.json"
pytestmark = pytest.mark.skipif(not os.environ.get("AWS_ACCESS_KEY_ID") or not OUT.exists(),
                                reason="needs a deployed pipeline and AWS credentials")
GOOD = {"island": "Biscoe", "sex": "MALE", "bill_length_mm": 50.0, "bill_depth_mm": 15.5,
        "flipper_length_mm": 225, "body_mass_g": 5500}
RESULTS = {}


@pytest.fixture(scope="module")
def ctx():
    import boto3
    from pipeline.config import CLEAN_KEY, FEATURES_KEY, METRICS_KEY, MODEL_KEY, RAW_KEY
    o = json.loads(OUT.read_text())
    return {"o": o, "s3": boto3.client("s3", region_name=o["account_region"]),
            "keys": {"raw": (o["raw_bucket"], RAW_KEY), "clean": (o["processed_bucket"], CLEAN_KEY),
                     "features": (o["processed_bucket"], FEATURES_KEY), "model": (o["processed_bucket"], MODEL_KEY),
                     "metrics": (o["processed_bucket"], METRICS_KEY)}}


def read_csv(ctx, name):
    b, k = ctx["keys"][name]
    return list(csv.DictReader(io.StringIO(ctx["s3"].get_object(Bucket=b, Key=k)["Body"].read().decode())))


def test_every_stage_wrote_its_output(ctx):
    for name, (b, k) in ctx["keys"].items():
        assert ctx["s3"].head_object(Bucket=b, Key=k)["ContentLength"] > 0, name


def test_row_and_column_counts_reconcile(ctx):
    raw, clean, feats = read_csv(ctx, "raw"), read_csv(ctx, "clean"), read_csv(ctx, "features")
    rep = ctx["o"]["clean_report"]
    assert rep["rows_in"] == len(raw) and rep["rows_out"] == len(clean) == len(feats)
    assert rep["rows_in"] - rep["rows_out"] == (rep["missing_numeric_dropped"] + rep["out_of_range_dropped"]
                                                + rep["duplicates_dropped"])
    RESULTS["shapes"] = {"raw": [len(raw), len(raw[0])], "clean": [len(clean), len(clean[0])],
                         "features": [len(feats), len(feats[0])]}


def test_glue_run_succeeded(ctx):
    assert ctx["o"]["glue_run"]["state"] == "SUCCEEDED"


def post(body):
    t = time.perf_counter()
    r = requests.post(json.loads(OUT.read_text())["api_url"], json=body, timeout=60)
    return r, (time.perf_counter() - t) * 1000


def test_api_single_prediction():
    r, ms = post(GOOD)
    assert r.status_code == 200, r.text
    p = r.json()["predictions"][0]
    assert p["species"] in {"Adelie", "Chinstrap", "Gentoo"}
    assert abs(sum(p["probabilities"].values()) - 1) < 1e-3
    RESULTS["first_request_ms"] = round(ms)
    RESULTS["single_example"] = {"request": GOOD, "response": r.json()}


def test_api_matches_offline_model_on_test_split(ctx):
    import joblib
    feats = [f for f in read_csv(ctx, "features") if f["split"] == "test"]
    b, k = ctx["keys"]["model"]
    model = joblib.load(io.BytesIO(ctx["s3"].get_object(Bucket=b, Key=k)["Body"].read()))
    records = [{"island": next(v.split("_")[1] for v in ("island_Biscoe", "island_Dream", "island_Torgersen") if f[v] == "1"),
                "sex": next(v.split("_")[1] for v in ("sex_FEMALE", "sex_MALE", "sex_UNKNOWN") if f[v] == "1"),
                **{c: float(f[c]) for c in ("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")}}
               for f in feats]
    r, ms = post({"instances": records})
    assert r.status_code == 200, r.text
    api = [p["species"] for p in r.json()["predictions"]]
    X = [[float(f[c]) for c in model.feature_names_] for f in feats]
    assert api == list(model.predict(X))
    acc = sum(a == f["species"] for a, f in zip(api, feats)) / len(feats)
    RESULTS["batch"] = {"records": len(records), "ms": round(ms), "api_accuracy_on_test_split": round(acc, 4),
                        "agreement_with_offline_model": 1.0}


@pytest.mark.parametrize("body,why", [("{bad json", "malformed JSON"), ({"instances": []}, "empty batch"),
                                      ({**GOOD, "body_mass_g": "heavy"}, "non-numeric value"),
                                      ({**GOOD, "island": "Mars"}, "unknown island"),
                                      ({**GOOD, "flipper_length_mm": 900}, "out of range")])
def test_api_rejects_invalid_input(body, why):
    url = json.loads(OUT.read_text())["api_url"]
    r = requests.post(url, data=body, headers={"Content-Type": "application/json"}, timeout=30) \
        if isinstance(body, str) else requests.post(url, json=body, timeout=30)
    assert r.status_code == 400, (why, r.text)
    RESULTS.setdefault("invalid_inputs", {})[why] = {"status": r.status_code, "body": r.json()}


def test_api_warm_latency():
    times = [post(GOOD)[1] for _ in range(20)]
    RESULTS["warm_latency_ms"] = {"n": 20, "median": round(statistics.median(times)),
                                  "p95": round(sorted(times)[18]), "max": round(max(times))}
    assert statistics.median(times) < 3000


def teardown_module(module):
    if RESULTS:
        (ROOT / "results" / "api_test.json").write_text(json.dumps(RESULTS, indent=2))
