"""Phase 1 unit and mocked-AWS tests. No network, no AWS account."""
from __future__ import annotations

import io
import json
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pytest
from botocore.exceptions import ConnectTimeoutError
from botocore.stub import Stubber
from moto import mock_aws

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import sm as cli  # noqa: E402
from monitoring import artifacts, jobs, logs  # noqa: E402
from monitoring.aws import AwsCallError, call, client, redact  # noqa: E402
from training import checkpointing as ck, inputs, job, train  # noqa: E402

REGION, BUCKET = "us-east-1", "test-bucket"
ROLE = "arn:aws:iam::123456789012:role/grpo-sm-recover-execution"
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def fake_credentials(monkeypatch):
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(k, "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    monkeypatch.delenv("AWS_PROFILE", raising=False)


@pytest.fixture
def cfg():
    return job.load_config()


@pytest.fixture
def request_(cfg):
    return job.build_request(cfg, run_id="t1", attempt=1, bucket=BUCKET, role_arn=ROLE, inputs_prefix="inputs/abc")


def checkpoint(root: Path, step: int, payload: bytes = b"weights") -> Path:
    d = root / f"checkpoint-{step}"
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(payload)
    (d / "trainer_state.json").write_text("{}")
    ck.write_manifest(d, step=step)
    return d


# --- configuration and request ---

def test_request_is_valid_for_the_real_api_model(cfg, request_):
    sm = client("sagemaker", REGION)
    with Stubber(sm) as s:  # Stubber validates parameters against the botocore service model
        s.add_response("create_training_job", {"TrainingJobArn": "arn:aws:sagemaker:us-east-1:123456789012:training-job/x"}, request_)
        assert job.submit(sm, cfg, request_, approved_usd=1) == "grpo-sm-recover-t1-a1"


def test_request_guardrails(request_):
    assert request_["EnableNetworkIsolation"] is True
    assert "@sha256:" in request_["AlgorithmSpecification"]["TrainingImage"]
    assert request_["StoppingCondition"]["MaxRuntimeInSeconds"] <= job.HARD_MAX_RUNTIME


def test_attempts_share_checkpoints(cfg, request_):
    second = job.build_request(cfg, run_id="t1", attempt=2, bucket=BUCKET, role_arn=ROLE, inputs_prefix="inputs/abc")
    assert second["CheckpointConfig"] == request_["CheckpointConfig"]
    assert second["TrainingJobName"] != request_["TrainingJobName"]


@pytest.mark.parametrize("patch", [
    {"max_runtime_seconds": 7200}, {"instance_count": 2}, {"image": {"digest": "latest"}}, {"model": {"revision": "main"}},
    {"hyperparameters": {"save_steps": 500}}, {"hyperparameters": {"learning_rate": float("nan")}}, {"hyperparameters": {"typo": 1}},
])
def test_invalid_configs_are_rejected(cfg, patch):
    for k, v in patch.items():
        cfg[k] = {**cfg[k], **v} if isinstance(v, dict) else v
    with pytest.raises(ValueError):
        job.validate(cfg)


def test_config_matches_terraform_and_requirements(cfg):
    tf = (ROOT / "terraform/variables.tf").read_text()
    assert f'"{cfg["project"]}"' in tf and f'"{cfg["instance_type"]}"' in tf and cfg["image"]["repository"] in tf
    pins = (ROOT / "requirements-train.txt").read_text()
    assert all(f"{p}=={v}" in pins for p, v in cfg["image"]["packages"].items())


@pytest.mark.parametrize("approved", [None, 0, 0.36])
def test_submit_needs_cost_approval(cfg, request_, approved):
    with pytest.raises(job.CostApprovalError):
        job.submit(None, cfg, request_, approved_usd=approved)


def test_metric_regexes_match_training_output(request_, capsys):
    import re
    train.emit("metric", step=1, train_loss=2.5, learning_rate=5e-05, eval_loss=1.0, grad_norm=3.0, gpu_peak_gb=4.1)
    line = capsys.readouterr().out
    got = {m["Name"]: float(re.search(m["Regex"], line)[1]) for m in request_["AlgorithmSpecification"]["MetricDefinitions"]}
    assert got == {"train_loss": 2.5, "eval_loss": 1.0, "grad_norm": 3.0, "learning_rate": 5e-05, "gpu_peak_gb": 4.1}


# --- AWS errors ---

def test_client_error_keeps_code_and_request_id():
    sm = client("sagemaker", REGION)
    with Stubber(sm) as s:
        s.add_client_error("describe_training_job", "AccessDeniedException", "user in 123456789012 denied", 403, response_meta={"RequestId": "req-1"})
        with pytest.raises(AwsCallError) as e:
            jobs.describe(sm, "j")
    d = e.value.to_dict()
    assert (d["code"], d["request_id"], d["transient"]) == ("AccessDeniedException", "req-1", False)
    assert "123456789012" not in d["message"]


def test_parameter_errors_are_not_transient():
    with pytest.raises(AwsCallError) as e:
        call(client("sagemaker", REGION), "describe_training_job", Wrong=1)
    assert e.value.code == "ParamValidationError" and not e.value.transient


def test_redact_leaves_other_numbers():
    assert redact("arn:123456789012:x 1234567890123") == "arn:<account>:x 1234567890123"


class FakeSM:
    """Returns or raises each scripted item in turn."""
    def __init__(self, describe=(), create=None):
        self.items, self.create, self.stopped = list(describe), create, []

    def describe_training_job(self, TrainingJobName):
        x = self.items.pop(0)
        if isinstance(x, Exception):
            raise x
        return {"TrainingJobName": TrainingJobName, "TrainingJobStatus": x, "SecondaryStatus": x}

    def create_training_job(self, **_):
        raise self.create

    def stop_training_job(self, TrainingJobName):
        self.stopped.append(TrainingJobName)


TIMEOUT = ConnectTimeoutError(endpoint_url="https://x")


def test_submit_detects_a_create_whose_response_was_lost(cfg, request_):
    assert job.submit(FakeSM(["InProgress"], TIMEOUT), cfg, request_, approved_usd=1) == request_["TrainingJobName"]
    with pytest.raises(AwsCallError):
        job.submit(FakeSM([TIMEOUT], TIMEOUT), cfg, request_, approved_usd=1)


def test_wait_tolerates_brief_outage_and_reports_changes():
    seen = []
    d = jobs.wait(FakeSM(["InProgress", TIMEOUT, "InProgress", "Completed"]), "j", timeout=100, poll=1, sleep=lambda _: None,
                  on_change=lambda d: seen.append(d["TrainingJobStatus"]))
    assert d["TrainingJobStatus"] == "Completed" and seen == ["InProgress", "Completed"]


def test_wait_is_bounded():
    t = iter(range(100))
    with pytest.raises(TimeoutError):
        jobs.wait(FakeSM(["InProgress"] * 50), "j", timeout=5, poll=1, sleep=lambda _: None, clock=lambda: next(t))
    with pytest.raises(AwsCallError):
        jobs.wait(FakeSM([TIMEOUT] * 9), "j", timeout=1e9, poll=1, sleep=lambda _: None)


def test_stop_only_acts_on_running_jobs():
    running, done = FakeSM(["InProgress"]), FakeSM(["Completed"])
    assert job.stop(running, "j") == "Stopping" and running.stopped == ["j"]
    assert job.stop(done, "j") == "Completed" and done.stopped == []


# --- failure evidence ---

def described(reason, status="Failed"):
    return {"TrainingJobName": "j", "TrainingJobStatus": status, "SecondaryStatus": status, "FailureReason": reason,
            "SecondaryStatusTransitions": [{"Status": "Training", "StartTime": NOW, "EndTime": NOW}, {"Status": status, "StartTime": NOW}]}


def test_failure_evidence_from_container_record():
    rec = {"error_type": "OutOfMemoryError", "phase": "train", "step": 7, "message": "CUDA out of memory"}
    e = jobs.failure_evidence(described(f"AlgorithmError: {json.dumps(rec)}, exit code: 1"))
    assert e["container_record"] == rec and e["exit_code"] == 1 and e["reported_class"] == "AlgorithmError" and e["ended_during"] == "Training"


def test_failure_evidence_survives_truncation_and_absence():
    e = jobs.failure_evidence(described('AlgorithmError: {"error_type": "Val'))
    assert e["container_record"] is None and "Val" in e["failure_reason"]
    assert jobs.failure_evidence(described("", "Stopped"))["reported_class"] is None
    assert jobs.failure_evidence(described("", "Completed")) is None


# --- checkpoints ---

def test_checkpoint_roundtrip_and_selection(tmp_path):
    checkpoint(tmp_path, 9)
    new = checkpoint(tmp_path, 10)
    (tmp_path / "checkpoint-tmp").mkdir()
    assert ck.latest_valid(tmp_path) == (new, {})
    assert ck.latest_valid(tmp_path / "absent") == (None, {})


@pytest.mark.parametrize("damage, expected", [
    (lambda d: (d / "model.safetensors").write_bytes(b"weighXs"), "hash mismatch"),
    (lambda d: (d / "model.safetensors").write_bytes(b"w"), "size mismatch"),
    (lambda d: (d / "model.safetensors").unlink(), "missing"),
    (lambda d: (d / ck.MANIFEST).unlink(), "manifest missing"),
    (lambda d: (d / ck.MANIFEST).write_text("{"), "manifest unreadable"),
])
def test_damaged_checkpoint_falls_back(tmp_path, damage, expected):
    old, new = checkpoint(tmp_path, 1), checkpoint(tmp_path, 2)
    damage(new)
    best, rejected = ck.latest_valid(tmp_path)
    assert best == old and expected in rejected["checkpoint-2"][0]


def test_sagemaker_upload_markers_are_ignored(tmp_path):
    """Regression: the first SageMaker run listed these transient files, so every checkpoint looked incomplete."""
    d = checkpoint(tmp_path, 1)
    for suffix in ("uploaded", "uploading"):
        (d / f"model.safetensors.sagemaker-{suffix}").write_text("")
    manifest = ck.write_manifest(d, step=1)
    assert set(manifest["files"]) == {"model.safetensors", "trainer_state.json"}
    manifest["files"]["config.json.sagemaker-uploaded"] = {"size": 0, "sha256": ""}  # as written by the first run
    (d / ck.MANIFEST).write_text(json.dumps(manifest))
    assert ck.verify(d) == []


# --- S3, logs, cleanup (moto) ---

@pytest.fixture
def s3():
    with mock_aws():
        c = boto3.client("s3", region_name=REGION)
        c.create_bucket(Bucket=BUCKET)
        c.put_bucket_versioning(Bucket=BUCKET, VersioningConfiguration={"Status": "Enabled"})
        yield c


def test_inspect_checkpoints_in_s3(s3, tmp_path):
    checkpoint(tmp_path, 50), checkpoint(tmp_path, 100)
    cli.upload(s3, BUCKET, tmp_path, "runs/t1/checkpoints")
    s3.delete_object(Bucket=BUCKET, Key="runs/t1/checkpoints/checkpoint-100/model.safetensors")
    a, b = artifacts.inspect_checkpoints(s3, f"s3://{BUCKET}/runs/t1/checkpoints/")
    assert (a["step"], a["sizes_ok"], a["problems"]) == (100, False, ["missing: model.safetensors"]) and b["sizes_ok"]


def test_verify_model(s3, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "model.safetensors").write_bytes(b"w")
    ck.write_manifest(src, step=5, eval_loss=1.5)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(src, arcname=".")
    s3.put_object(Bucket=BUCKET, Key="m.tar.gz", Body=buf.getvalue())
    r = artifacts.verify_model(s3, f"s3://{BUCKET}/m.tar.gz", tmp_path / "w")
    assert r["ok"] and r["step"] == 5 and r["eval_loss"] == 1.5


def test_verify_model_rejects_path_traversal(s3, tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.addfile(tarfile.TarInfo("../escape"), io.BytesIO())
    s3.put_object(Bucket=BUCKET, Key="m.tar.gz", Body=buf.getvalue())
    with pytest.raises(tarfile.FilterError):
        artifacts.verify_model(s3, f"s3://{BUCKET}/m.tar.gz", tmp_path / "w")


def test_upload_is_idempotent_and_cleanup_is_scoped(s3, tmp_path):
    (tmp_path / "f").write_text("x")
    assert cli.upload(s3, BUCKET, tmp_path, "runs/a") == 1 and cli.upload(s3, BUCKET, tmp_path, "runs/a") == 0
    cli.upload(s3, BUCKET, tmp_path, "runs/ab")
    s3.delete_object(Bucket=BUCKET, Key="runs/a/f")  # leaves a version and a delete marker
    assert cli.cleanup(s3, BUCKET, "runs/a", execute=False) == {"prefix": "runs/a/", "versions": 2, "bytes": 1, "deleted": False, "errors": []}
    assert cli.cleanup(s3, BUCKET, "runs/a", execute=True)["deleted"]
    left = s3.list_object_versions(Bucket=BUCKET)
    assert [v["Key"] for v in left["Versions"]] == ["runs/ab/f"] and "DeleteMarkers" not in left
    for bad in ("", "runs", "runs/", "other/x", "runs/a/b"):
        with pytest.raises(ValueError):
            cli.cleanup(s3, BUCKET, bad, execute=True)


def test_logs_fetch_and_parse():
    with mock_aws():
        c = boto3.client("logs", region_name=REGION)
        assert logs.fetch(c, "j") == []  # no log group yet
        c.create_log_group(logGroupName=logs.GROUP)
        for s in ("j/algo-1-1", "j2/algo-1-1"):
            c.create_log_stream(logGroupName=logs.GROUP, logStreamName=s)
        t = int(datetime.now(timezone.utc).timestamp() * 1000)
        c.put_log_events(logGroupName=logs.GROUP, logStreamName="j/algo-1-1", logEvents=[
            {"timestamp": t, "message": '{"event": "start"}'}, {"timestamp": t + 1, "message": "noise"}, {"timestamp": t + 2, "message": '{"event": "tru'}])
        lines = logs.fetch(c, "j")
        assert len(lines) == 3 and logs.events(lines) == [{"event": "start"}]


# --- data ---

def test_split_is_deterministic_disjoint_and_deduplicated():
    rows = [{"instruction": f"q{i % 40}", "context": "", "response": "a"} for i in range(80)] + [{"instruction": "x", "context": "", "response": " "}]
    a, b = inputs.split(rows, 30, 10, 1), inputs.split(rows, 30, 10, 1)
    assert a == b and not {e["prompt"] for e in a[0]} & {e["prompt"] for e in a[1]}
    with pytest.raises(ValueError):
        inputs.split(rows, 31, 10, 1)


# --- a failed sign-in must not fall through to another identity (incident of 2026-12-26) ---

def source_env(tmp_path, shell: str, aws: str) -> dict:
    import os
    import shutil
    import subprocess
    if not shutil.which(shell):
        pytest.skip(f"{shell} is not installed")
    for name, body in {"terraform": "echo value", "aws": aws}.items():
        (tmp_path / name).write_text(f"#!/bin/sh\n{body}\n")
        (tmp_path / name).chmod(0o755)
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "AWS_PROFILE": "user", "HOME": str(tmp_path)}
    out = subprocess.run([shell, "-c", 'source scripts/env.sh; echo "$?|${AWS_PROFILE-unset}|${AWS_ACCESS_KEY_ID-unset}|${AWS_SESSION_TOKEN-unset}"'], cwd=ROOT, env=env, capture_output=True, text=True)
    return out.stdout.strip()


@pytest.mark.parametrize("shell", ["bash", "zsh"])
def test_env_script_exports_nothing_when_the_role_cannot_be_assumed(tmp_path, shell):
    assert source_env(tmp_path, shell, "exit 254") == "1|user|unset|unset"
    assert source_env(tmp_path, shell, "echo") == "1|user|unset|unset"
    assert source_env(tmp_path, shell, "printf 'ID\\tSECRET\\tTOKEN\\n'") == "0|unset|ID|TOKEN"


def test_client_refuses_long_lived_keys(tmp_path, monkeypatch):
    """Exactly the state the old script left behind: empty keys, no profile, a `default` section on disk."""
    f = tmp_path / "credentials"
    f.write_text("[default]\naws_access_key_id = testing\naws_secret_access_key = testing\n")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(f))
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(k, "")
    with pytest.raises(RuntimeError, match="no operator role session"):
        client("sagemaker", REGION)


def test_error_text_keeps_the_request_id():
    e = AwsCallError("create_training_job", "ResourceLimitExceeded", "text", request_id="abc-1", http_status=400)
    assert str(e) == "create_training_job: ResourceLimitExceeded: text (request abc-1)" and not e.transient
