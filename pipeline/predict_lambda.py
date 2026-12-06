"""
AWS Lambda behind API Gateway: returns species predictions for JSON input.
POST /predict with one record or {"instances": [...]} (up to 100 records).
Each record: island, sex, bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g.
The model is downloaded from S3 once per container (cold start) and cached in memory.
Invalid input returns HTTP 400 with the list of problems.
"""
import json
import os

ISLANDS = ["Biscoe", "Dream", "Torgersen"]
SEXES = ["FEMALE", "MALE", "UNKNOWN"]
NUMERIC = {"bill_length_mm": (25, 70), "bill_depth_mm": (10, 25),
           "flipper_length_mm": (160, 240), "body_mass_g": (2500, 6500)}
_MODEL = None


def load_model():
    global _MODEL
    if _MODEL is None:
        import boto3
        import joblib
        path = "/tmp/model.pkl"
        boto3.client("s3").download_file(os.environ["MODEL_BUCKET"], os.environ["MODEL_KEY"], path)
        _MODEL = joblib.load(path)
    return _MODEL


def validate(rec):
    errs, row = [], {}
    if not isinstance(rec, dict):
        return None, ["each record must be a JSON object"]
    for c, (lo, hi) in NUMERIC.items():
        v = rec.get(c)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            errs.append(f"{c} must be a number")
        elif not lo <= v <= hi:
            errs.append(f"{c} must be between {lo} and {hi}")
        else:
            row[c] = float(v)
    island = str(rec.get("island", "")).strip().title()
    if island not in ISLANDS:
        errs.append(f"island must be one of {ISLANDS}")
    sex = str(rec.get("sex", "UNKNOWN")).strip().upper() or "UNKNOWN"
    if sex not in SEXES:
        errs.append(f"sex must be one of {SEXES}")
    if errs:
        return None, errs
    row.update({f"island_{v}": int(island == v) for v in ISLANDS})
    row.update({f"sex_{v}": int(sex == v) for v in SEXES})
    return row, []


def predict(model, records):
    import numpy as np
    rows, problems = [], {}
    for i, rec in enumerate(records):
        row, errs = validate(rec)
        if errs:
            problems[str(i)] = errs
        rows.append(row)
    if problems:
        return 400, {"error": "invalid input", "details": problems}
    X = np.array([[r[c] for c in model.feature_names_] for r in rows], dtype=float)
    labels = model.predict(X)
    probs = model.predict_proba(X)
    out = [{"species": str(l), "probabilities": {str(c): round(float(p), 4) for c, p in zip(model.classes_, pr)}}
           for l, pr in zip(labels, probs)]
    return 200, {"predictions": out, "model": os.environ.get("MODEL_KEY", "local")}


def _response(code, body):
    return {"statusCode": code, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}


def handler(event, context):
    body = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        import base64
        body = base64.b64decode(body).decode("utf-8")
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return _response(400, {"error": "body must be valid JSON"})
    records = payload.get("instances", [payload]) if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not records or len(records) > 100:
        return _response(400, {"error": "send one record or 'instances' with 1 to 100 records"})
    code, body = predict(load_model(), records)
    return _response(code, body)
