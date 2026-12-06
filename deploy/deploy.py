"""
Infrastructure as Python (boto3). Each command is idempotent: it creates what is missing
and updates what exists.
  python -m deploy.deploy infra    S3 buckets, IAM roles, cleaning Lambda + S3 trigger, Glue job
  python -m deploy.deploy wait-etl wait for the Lambda clean file and the Glue run it started
  python -m deploy.deploy api      sklearn layer, prediction Lambda, API Gateway HTTP API
Outputs (bucket names, API URL, run ids) are written to results/outputs.json.
"""
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from pipeline.config import CLEAN_KEY, FEATURES_KEY, MODEL_KEY, RAW_KEY, REGION, names

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "outputs.json"
session = boto3.Session(region_name=REGION)
s3, iam, lam, glue = (session.client(x) for x in ("s3", "iam", "lambda", "glue"))
ACCOUNT = session.client("sts").get_caller_identity()["Account"]
N = names(ACCOUNT)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def outputs(update=None):
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    if update:
        data.update(update)
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(data, indent=2))
    return data


def bucket(name):
    try:
        s3.head_bucket(Bucket=name)
    except ClientError:
        kw = {} if REGION == "us-east-1" else {"CreateBucketConfiguration": {"LocationConstraint": REGION}}
        s3.create_bucket(Bucket=name, **kw)
        log(f"created bucket {name}")
    s3.put_public_access_block(Bucket=name, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    s3.put_bucket_encryption(Bucket=name, ServerSideEncryptionConfiguration={
        "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]})


def role(name, service, policy, managed=()):
    trust = {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Principal": {"Service": service}, "Action": "sts:AssumeRole"}]}
    try:
        arn = iam.get_role(RoleName=name)["Role"]["Arn"]
        new = False
    except ClientError:
        arn = iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
        new = True
        log(f"created role {name}")
    iam.put_role_policy(RoleName=name, PolicyName=f"{name}-access", PolicyDocument=json.dumps(policy))
    for m in managed:
        iam.attach_role_policy(RoleName=name, PolicyArn=m)
    return arn, new


def zip_files(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in files:
            z.write(src, arc)
    return buf.getvalue()


def function(name, role_arn, code, handler, env, layers=(), memory=256, timeout=60):
    for attempt in range(12):  # a new IAM role takes a few seconds to become usable by Lambda
        try:
            try:
                lam.get_function(FunctionName=name)
                lam.update_function_code(FunctionName=name, ZipFile=code)
                lam.get_waiter("function_updated_v2").wait(FunctionName=name)
                lam.update_function_configuration(FunctionName=name, Role=role_arn, Handler=handler,
                                                  Environment={"Variables": env}, Layers=list(layers),
                                                  MemorySize=memory, Timeout=timeout)
                lam.get_waiter("function_updated_v2").wait(FunctionName=name)
                log(f"updated function {name}")
            except lam.exceptions.ResourceNotFoundException:
                lam.create_function(FunctionName=name, Runtime="python3.12", Role=role_arn, Handler=handler,
                                    Code={"ZipFile": code}, Environment={"Variables": env}, Layers=list(layers),
                                    MemorySize=memory, Timeout=timeout, Architectures=["x86_64"])
                lam.get_waiter("function_active_v2").wait(FunctionName=name)
                log(f"created function {name}")
            return lam.get_function(FunctionName=name)["Configuration"]["FunctionArn"]
        except ClientError as e:
            if "assume" in str(e).lower() and attempt < 11:
                time.sleep(5)
                continue
            raise


def allow_invoke(fn, sid, principal, source_arn):
    try:
        lam.add_permission(FunctionName=fn, StatementId=sid, Action="lambda:InvokeFunction",
                           Principal=principal, SourceArn=source_arn, SourceAccount=ACCOUNT)
    except lam.exceptions.ResourceConflictException:
        pass


def infra():
    raw, proc = N["raw_bucket"], N["processed_bucket"]
    for b in (raw, proc):
        bucket(b)
    s3_arns = [f"arn:aws:s3:::{b}" for b in (raw, proc)] + [f"arn:aws:s3:::{b}/*" for b in (raw, proc)]
    lambda_policy = {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket"], "Resource": s3_arns},
        {"Effect": "Allow", "Action": ["glue:StartJobRun"],
         "Resource": f"arn:aws:glue:{REGION}:{ACCOUNT}:job/{N['glue_job']}"},
        {"Effect": "Allow", "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
         "Resource": "*"}]}
    lambda_role, new1 = role(N["lambda_role"], "lambda.amazonaws.com", lambda_policy)
    glue_policy = {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket"], "Resource": s3_arns}]}
    glue_role, new2 = role(N["glue_role"], "glue.amazonaws.com", glue_policy,
                           managed=["arn:aws:iam::aws:policy/service-role/AWSGlueServiceRole"])
    if new1 or new2:
        time.sleep(12)

    # Glue Python shell job (smallest capacity, 0.0625 DPU)
    s3.upload_file(str(ROOT / "pipeline" / "glue_job.py"), proc, "scripts/glue_job.py")
    job = {"Role": glue_role, "Command": {"Name": "pythonshell", "PythonVersion": "3.9",
                                          "ScriptLocation": f"s3://{proc}/scripts/glue_job.py"},
           "DefaultArguments": {"--PROCESSED_BUCKET": proc, "--CLEAN_KEY": CLEAN_KEY, "--FEATURES_KEY": FEATURES_KEY},
           "MaxCapacity": 0.0625, "Timeout": 10, "MaxRetries": 0, "GlueVersion": "3.0",
           "ExecutionProperty": {"MaxConcurrentRuns": 3}}
    try:
        glue.get_job(JobName=N["glue_job"])
        glue.update_job(JobName=N["glue_job"], JobUpdate=job)
        log(f"updated Glue job {N['glue_job']}")
    except glue.exceptions.EntityNotFoundException:
        glue.create_job(Name=N["glue_job"], **job)
        log(f"created Glue job {N['glue_job']}")

    # Cleaning Lambda, triggered by new objects under raw/
    code = zip_files([(ROOT / "pipeline" / "clean_lambda.py", "clean_lambda.py")])
    fn = function(N["clean_function"], lambda_role, code, "clean_lambda.handler",
                  {"PROCESSED_BUCKET": proc, "CLEAN_KEY": CLEAN_KEY, "GLUE_JOB": N["glue_job"]})
    allow_invoke(N["clean_function"], "s3-raw-trigger", "s3.amazonaws.com", f"arn:aws:s3:::{raw}")
    s3.put_bucket_notification_configuration(Bucket=raw, NotificationConfiguration={
        "LambdaFunctionConfigurations": [{"LambdaFunctionArn": fn, "Events": ["s3:ObjectCreated:*"],
                                          "Filter": {"Key": {"FilterRules": [{"Name": "prefix", "Value": "raw/"}]}}}]})
    log("S3 trigger connected: raw/ uploads invoke the cleaning Lambda, which starts the Glue job")
    outputs({"account_region": REGION, **{k: v for k, v in N.items()}, "clean_function_arn": fn})


def wait_etl(timeout=900):
    start = time.time()
    since = outputs().get("ingest_time", 0)
    proc = N["processed_bucket"]
    log("waiting for the Lambda output ...")
    while True:
        try:
            head = s3.head_object(Bucket=proc, Key=CLEAN_KEY)
            if head["LastModified"].timestamp() >= since - 5:
                break
        except ClientError:
            pass
        if time.time() - start > timeout:
            sys.exit("timed out waiting for the cleaning Lambda")
        time.sleep(3)
    clean_s = round(time.time() - since, 1)
    report = json.loads(s3.get_object(Bucket=proc, Key=CLEAN_KEY.replace(".csv", "_report.json"))["Body"].read())
    log(f"Lambda cleaning report: {report}")
    run_id = report.get("glue_job_run_id")
    if not run_id:
        sys.exit(f"the cleaning Lambda did not start Glue: {report.get('glue_start_error')}")
    log(f"waiting for Glue run {run_id} ...")
    while True:
        run = glue.get_job_run(JobName=N["glue_job"], RunId=run_id)["JobRun"]
        if run["JobRunState"] in ("SUCCEEDED", "FAILED", "STOPPED", "TIMEOUT", "ERROR"):
            break
        if time.time() - start > timeout:
            sys.exit("timed out waiting for Glue")
        time.sleep(10)
    if run["JobRunState"] != "SUCCEEDED":
        sys.exit(f"Glue run ended {run['JobRunState']}: {run.get('ErrorMessage')}")
    summary = json.loads(s3.get_object(Bucket=proc, Key=FEATURES_KEY.replace(".csv", "_summary.json"))["Body"].read())
    log(f"Glue {run['JobRunState']} in {run.get('ExecutionTime')} s: {summary}")
    outputs({"clean_report": report, "glue_run": {"id": run_id, "state": run["JobRunState"],
             "execution_seconds": run.get("ExecutionTime"), "dpu": run.get("MaxCapacity")},
             "features_summary": summary, "seconds_upload_to_clean_file": clean_s})


def api(layer_zip=ROOT / "build" / "sklearn_layer.zip"):
    proc = N["processed_bucket"]
    key = "layers/sklearn_layer.zip"
    s3.upload_file(str(layer_zip), proc, key)
    layer = lam.publish_layer_version(LayerName=N["layer"], Content={"S3Bucket": proc, "S3Key": key},
                                      CompatibleRuntimes=["python3.12"], CompatibleArchitectures=["x86_64"],
                                      Description="scikit-learn, scipy, numpy, pandas, joblib")["LayerVersionArn"]
    log(f"published layer {layer}")
    lambda_role = iam.get_role(RoleName=N["lambda_role"])["Role"]["Arn"]
    code = zip_files([(ROOT / "pipeline" / "predict_lambda.py", "predict_lambda.py")])
    fn = function(N["predict_function"], lambda_role, code, "predict_lambda.handler",
                  {"MODEL_BUCKET": proc, "MODEL_KEY": MODEL_KEY}, layers=[layer], memory=1024, timeout=30)

    gw = session.client("apigatewayv2")
    existing = [a for a in gw.get_apis()["Items"] if a["Name"] == N["api"]]
    api_id = existing[0]["ApiId"] if existing else gw.create_api(Name=N["api"], ProtocolType="HTTP")["ApiId"]
    integ = [i for i in gw.get_integrations(ApiId=api_id)["Items"] if i.get("IntegrationUri") == fn]
    integ_id = integ[0]["IntegrationId"] if integ else gw.create_integration(
        ApiId=api_id, IntegrationType="AWS_PROXY", IntegrationUri=fn, PayloadFormatVersion="2.0")["IntegrationId"]
    if not any(r["RouteKey"] == "POST /predict" for r in gw.get_routes(ApiId=api_id)["Items"]):
        gw.create_route(ApiId=api_id, RouteKey="POST /predict", Target=f"integrations/{integ_id}")
    if not any(s["StageName"] == "$default" for s in gw.get_stages(ApiId=api_id)["Items"]):
        gw.create_stage(ApiId=api_id, StageName="$default", AutoDeploy=True,
                        DefaultRouteSettings={"ThrottlingBurstLimit": 20, "ThrottlingRateLimit": 10})
    allow_invoke(N["predict_function"], "apigw-invoke", "apigateway.amazonaws.com",
                 f"arn:aws:execute-api:{REGION}:{ACCOUNT}:{api_id}/*/*/predict")
    url = f"https://{api_id}.execute-api.{REGION}.amazonaws.com/predict"
    log(f"API ready: POST {url}")
    outputs({"api_url": url, "api_id": api_id, "predict_function_arn": fn, "layer_arn": layer})


if __name__ == "__main__":
    {"infra": infra, "wait-etl": wait_etl, "api": api}[sys.argv[1]]()
