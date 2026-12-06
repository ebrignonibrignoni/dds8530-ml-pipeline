"""
AWS Lambda: cleaning and transformation.
Triggered by an S3 PUT event on the raw bucket. Reads the raw CSV, cleans it with the
standard library only (no dependencies), and writes the result to the processed bucket.
Cleaning rules:
  - trim whitespace, standardize categorical case (species/island Title Case, sex UPPER)
  - drop rows missing any numeric measurement (the model cannot use them)
  - replace missing sex with UNKNOWN (kept as its own category instead of dropping the row)
  - drop rows whose values fall outside plausible biological ranges
  - drop exact duplicate rows
A JSON report of every rule's effect is written next to the clean file.
"""
import csv
import io
import json
import os

RANGES = {"bill_length_mm": (25, 70), "bill_depth_mm": (10, 25),
          "flipper_length_mm": (160, 240), "body_mass_g": (2500, 6500)}
NUMERIC = list(RANGES)
OUT_BUCKET = os.environ.get("PROCESSED_BUCKET", "")
CLEAN_KEY = os.environ.get("CLEAN_KEY", "clean/penguins_clean.csv")


def _num(v):
    v = (v or "").strip()
    if v in ("", "NA", "NaN", "nan", "."):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def clean_rows(rows):
    """Pure function so the same logic is unit tested offline."""
    report = {"rows_in": 0, "missing_numeric_dropped": 0, "sex_imputed_unknown": 0,
              "out_of_range_dropped": 0, "duplicates_dropped": 0}
    out, seen = [], set()
    for r in rows:
        report["rows_in"] += 1
        rec = {"species": (r.get("species") or "").strip().title(),
               "island": (r.get("island") or "").strip().title()}
        nums = {c: _num(r.get(c)) for c in NUMERIC}
        if any(v is None for v in nums.values()) or not rec["species"]:
            report["missing_numeric_dropped"] += 1
            continue
        if any(not (lo <= nums[c] <= hi) for c, (lo, hi) in RANGES.items()):
            report["out_of_range_dropped"] += 1
            continue
        sex = (r.get("sex") or "").strip().upper()
        if sex not in ("MALE", "FEMALE"):
            sex = "UNKNOWN"
            report["sex_imputed_unknown"] += 1
        rec.update({c: nums[c] for c in NUMERIC})
        rec["sex"] = sex
        key = tuple(rec.values())
        if key in seen:
            report["duplicates_dropped"] += 1
            continue
        seen.add(key)
        out.append(rec)
    report["rows_out"] = len(out)
    report["columns_out"] = len(out[0]) if out else 0
    return out, report


def to_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["species", "island", *NUMERIC, "sex"])
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def handler(event, context):
    import boto3  # available in the Lambda runtime
    s3 = boto3.client("s3")
    rec = event["Records"][0]["s3"]
    bucket, key = rec["bucket"]["name"], rec["object"]["key"]
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
    rows, report = clean_rows(csv.DictReader(io.StringIO(body)))
    report["source"] = f"s3://{bucket}/{key}"
    s3.put_object(Bucket=OUT_BUCKET, Key=CLEAN_KEY, Body=to_csv(rows).encode(), ContentType="text/csv")
    glue_job = os.environ.get("GLUE_JOB")
    if glue_job:  # automation: a new clean file starts the Glue feature job
        try:
            report["glue_job_run_id"] = boto3.client("glue").start_job_run(JobName=glue_job)["JobRunId"]
        except Exception as e:  # recorded in the report instead of failing silently
            report["glue_start_error"] = str(e)
    s3.put_object(Bucket=OUT_BUCKET, Key=CLEAN_KEY.replace(".csv", "_report.json"),
                  Body=json.dumps(report, indent=2).encode(), ContentType="application/json")
    print(json.dumps(report))
    return report
