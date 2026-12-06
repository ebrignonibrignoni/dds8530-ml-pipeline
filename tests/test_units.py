"""Offline unit tests: cleaning, feature engineering, training and the API handler (no AWS needed)."""
import csv
import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import clean_lambda, glue_job, predict_lambda, train  # noqa: E402

RAW = """species,island,bill_length_mm,bill_depth_mm,flipper_length_mm,body_mass_g,sex
Adelie, torgersen ,39.1,18.7,181,3750,male
Adelie,Torgersen,39.1,18.7,181,3750,MALE
Adelie,Torgersen,NA,,,,
Gentoo,Biscoe,47.5,15.0,218,4950,
Chinstrap,Dream,46.5,17.9,192,3500,FEMALE
Gentoo,Biscoe,47.5,15.0,218,99999,FEMALE
"""
GOOD = {"island": "Biscoe", "sex": "MALE", "bill_length_mm": 50.0, "bill_depth_mm": 15.5,
        "flipper_length_mm": 225, "body_mass_g": 5500}


def test_cleaning_rules():
    rows, rep = clean_lambda.clean_rows(csv.DictReader(io.StringIO(RAW)))
    assert rep == {"rows_in": 6, "missing_numeric_dropped": 1, "sex_imputed_unknown": 1, "out_of_range_dropped": 1,
                   "duplicates_dropped": 1, "rows_out": 3, "columns_out": 7}
    assert rows[0]["island"] == "Torgersen" and rows[0]["sex"] == "MALE"
    assert rows[1]["sex"] == "UNKNOWN"


def test_features_are_one_hot_and_stratified():
    rows, _ = clean_lambda.clean_rows(csv.DictReader(open(ROOT / "data" / "penguins.csv")))
    feats = glue_job.build_features(rows)
    df = pd.DataFrame(feats)
    assert (df.filter(like="island_").sum(axis=1) == 1).all() and (df.filter(like="sex_").sum(axis=1) == 1).all()
    share = df.groupby("species").split.apply(lambda s: (s == "test").mean())
    assert share.between(0.23, 0.27).all()
    assert feats == glue_job.build_features(rows)  # reproducible


@pytest.fixture(scope="module")
def model():
    rows, _ = clean_lambda.clean_rows(csv.DictReader(open(ROOT / "data" / "penguins.csv")))
    m, metrics = train.train(pd.DataFrame(glue_job.build_features(rows)))
    assert metrics["test_f1_macro"] > metrics["cv_f1_macro"]["majority_baseline"]["mean_f1_macro"]
    return m


def call(model, monkeypatch, body, b64=False):
    monkeypatch.setattr(predict_lambda, "load_model", lambda: model)
    event = {"body": body if isinstance(body, str) else json.dumps(body)}
    if b64:
        import base64
        event = {"body": base64.b64encode(event["body"].encode()).decode(), "isBase64Encoded": True}
    r = predict_lambda.handler(event, None)
    return r["statusCode"], json.loads(r["body"])


def test_api_single_and_batch(model, monkeypatch):
    code, out = call(model, monkeypatch, GOOD)
    assert code == 200 and out["predictions"][0]["species"] == "Gentoo"
    assert abs(sum(out["predictions"][0]["probabilities"].values()) - 1) < 1e-3
    code, out = call(model, monkeypatch, {"instances": [GOOD, {**GOOD, "island": "Torgersen", "bill_length_mm": 38,
                                                               "bill_depth_mm": 19, "flipper_length_mm": 185,
                                                               "body_mass_g": 3600}]}, b64=True)
    assert code == 200 and [p["species"] for p in out["predictions"]] == ["Gentoo", "Adelie"]


@pytest.mark.parametrize("body", ["not json", {"instances": []}, {**GOOD, "body_mass_g": "heavy"},
                                  {**GOOD, "island": "Mars"}, {**GOOD, "flipper_length_mm": 900}])
def test_api_rejects_bad_input(model, monkeypatch, body):
    code, out = call(model, monkeypatch, body)
    assert code == 400 and "error" in out
