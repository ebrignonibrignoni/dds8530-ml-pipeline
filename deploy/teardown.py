"""Delete every resource the pipeline created (buckets and their objects, functions, layer versions,
Glue job, API, roles). Run from GitHub Actions with the 'teardown' workflow, or locally."""
import boto3
from botocore.exceptions import ClientError

from pipeline.config import REGION, names

session = boto3.Session(region_name=REGION)
N = names(session.client("sts").get_caller_identity()["Account"])


def quiet(fn, *a, **k):
    try:
        fn(*a, **k)
    except ClientError as e:
        print("  skipped:", e.response["Error"]["Code"])


def main():
    gw, lam, glue, iam = (session.client(x) for x in ("apigatewayv2", "lambda", "glue", "iam"))
    for a in gw.get_apis()["Items"]:
        if a["Name"] == N["api"]:
            quiet(gw.delete_api, ApiId=a["ApiId"])
    for f in (N["clean_function"], N["predict_function"]):
        quiet(lam.delete_function, FunctionName=f)
    for v in lam.list_layer_versions(LayerName=N["layer"]).get("LayerVersions", []):
        quiet(lam.delete_layer_version, LayerName=N["layer"], VersionNumber=v["Version"])
    quiet(glue.delete_job, JobName=N["glue_job"])
    s3 = session.resource("s3")
    for b in (N["raw_bucket"], N["processed_bucket"]):
        try:
            s3.Bucket(b).objects.all().delete()
            s3.Bucket(b).delete()
        except ClientError as e:
            print("  skipped:", e.response["Error"]["Code"])
    for r in (N["lambda_role"], N["glue_role"]):
        try:
            for p in iam.list_role_policies(RoleName=r)["PolicyNames"]:
                iam.delete_role_policy(RoleName=r, PolicyName=p)
            for p in iam.list_attached_role_policies(RoleName=r)["AttachedPolicies"]:
                iam.detach_role_policy(RoleName=r, PolicyArn=p["PolicyArn"])
            iam.delete_role(RoleName=r)
        except ClientError as e:
            print("  skipped:", e.response["Error"]["Code"])
    print("teardown complete")


if __name__ == "__main__":
    main()
