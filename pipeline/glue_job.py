"""
AWS Glue Python shell job: feature engineering (the automated ETL step).
Reads the clean CSV written by the Lambda function, one-hot encodes island and sex,
assigns a reproducible stratified train/test split, and writes the model-ready table.
Standard library plus boto3 only, so it runs on the smallest Glue capacity (0.0625 DPU).
Arguments: --PROCESSED_BUCKET, --CLEAN_KEY, --FEATURES_KEY
"""
import csv
import io
import json
import random
import sys

ISLANDS = ["Biscoe", "Dream", "Torgersen"]
SEXES = ["FEMALE", "MALE", "UNKNOWN"]
NUMERIC = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
SEED, TEST_SHARE = 8530, 0.25


def build_features(rows):
    rows = list(rows)
    by_class = {}
    for i, r in enumerate(rows):
        by_class.setdefault(r["species"], []).append(i)
    rng = random.Random(SEED)
    test = set()
    for idx in by_class.values():           # stratified: same test share in every species
        idx = sorted(idx)
        rng.shuffle(idx)
        test.update(idx[: round(len(idx) * TEST_SHARE)])
    out = []
    for i, r in enumerate(rows):
        f = {c: float(r[c]) for c in NUMERIC}
        f.update({f"island_{v}": int(r["island"] == v) for v in ISLANDS})
        f.update({f"sex_{v}": int(r["sex"] == v) for v in SEXES})
        f["species"] = r["species"]
        f["split"] = "test" if i in test else "train"
        out.append(f)
    return out


def to_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main(argv):
    import boto3
    args = {argv[i].lstrip("-"): argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}
    s3 = boto3.client("s3")
    b = args["PROCESSED_BUCKET"]
    body = s3.get_object(Bucket=b, Key=args["CLEAN_KEY"])["Body"].read().decode()
    feats = build_features(csv.DictReader(io.StringIO(body)))
    s3.put_object(Bucket=b, Key=args["FEATURES_KEY"], Body=to_csv(feats).encode(), ContentType="text/csv")
    summary = {"rows": len(feats), "columns": len(feats[0]),
               "train": sum(f["split"] == "train" for f in feats), "test": sum(f["split"] == "test" for f in feats)}
    s3.put_object(Bucket=b, Key=args["FEATURES_KEY"].replace(".csv", "_summary.json"), Body=json.dumps(summary).encode())
    print(json.dumps(summary))


if __name__ == "__main__":
    main(sys.argv[1:])
