"""Ingest: download the public dataset and upload it to the raw S3 bucket with boto3."""
import hashlib
import json
import time
import urllib.request

import boto3

from pipeline.config import DATASET_URL, RAW_KEY, REGION, names


def main():
    acct = boto3.client("sts").get_caller_identity()["Account"]
    raw = names(acct)["raw_bucket"]
    for attempt in range(3):  # retry transient network errors
        try:
            data = urllib.request.urlopen(DATASET_URL, timeout=30).read()
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    lines = data.decode().strip().splitlines()
    meta = {"rows": len(lines) - 1, "columns": len(lines[0].split(",")), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "source": DATASET_URL}
    t = time.time()
    boto3.client("s3", region_name=REGION).put_object(
        Bucket=raw, Key=RAW_KEY, Body=data, ContentType="text/csv",
        Metadata={"source": DATASET_URL, "sha256": meta["sha256"]})
    print(f"uploaded s3://{raw}/{RAW_KEY}: {json.dumps(meta)}")
    from deploy.deploy import outputs
    outputs({"ingest": meta, "ingest_time": t})


if __name__ == "__main__":
    main()
