"""Runs the deployment code against moto's in-memory AWS, so infrastructure changes are tested
without an AWS account. (moto does not implement Glue update_job, so it is stubbed on rerun.)"""
import importlib
import os
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def mocked(monkeypatch, tmp_path):
    for k, v in {"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test", "AWS_DEFAULT_REGION": "us-west-2",
                 "AWS_REGION": "us-west-2", "MOTO_IAM_LOAD_MANAGED_POLICIES": "true"}.items():
        monkeypatch.setenv(k, v)
    from moto import mock_aws
    with mock_aws():
        import deploy.deploy as d
        d = importlib.reload(d)
        monkeypatch.setattr(d, "OUT", tmp_path / "outputs.json")
        monkeypatch.setattr(d.time, "sleep", lambda s: None)
        yield d, tmp_path


def test_infra_and_api_deploy_idempotently(mocked):
    d, tmp = mocked
    d.infra()
    d.glue.update_job = lambda **k: None
    d.infra()
    layer = tmp / "layer.zip"
    with zipfile.ZipFile(layer, "w") as z:
        z.writestr("python/placeholder.py", "")
    d.api(layer)
    d.api(layer)
    o = d.outputs()
    assert o["api_url"].endswith("/predict") and o["raw_bucket"].startswith("ely-ml-raw-")
    notif = d.s3.get_bucket_notification_configuration(Bucket=o["raw_bucket"])
    assert notif["LambdaFunctionConfigurations"][0]["Filter"]["Key"]["FilterRules"][0]["Value"] == "raw/"
    assert len([a for a in d.session.client("apigatewayv2").get_apis()["Items"] if a["Name"] == "ely-ml-api"]) == 1
