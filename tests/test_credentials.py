"""A failed sign-in must stop, and must never fall through to another identity (incident of 2026-12-26). No network."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from monitoring import aws

ROOT = Path(__file__).resolve().parents[1]
NOBODY = "1|operator-role-not-assumed|unset|unset"
SHOW = 'echo "$?|${AWS_PROFILE-unset}|${AWS_ACCESS_KEY_ID-unset}|${AWS_SESSION_TOKEN-unset}"'
GOOD = "printf 'ID\\tSECRET\\tTOKEN\\n'"


@pytest.fixture(params=["bash", "zsh"])
def source(request, tmp_path):
    """Source a sign-in script with stand-ins for terraform and aws; every aws call is recorded with its profile."""
    if not shutil.which(request.param):
        pytest.skip(f"{request.param} is not installed")

    def run(script="env.sh", aws_cli=GOOD, terraform="echo value", arg="", after="", **env):
        for name, body in {"terraform": terraform, "aws": f'echo "${{AWS_PROFILE-unset}}" >> "{tmp_path}/calls"\n{aws_cli}'}.items():
            (tmp_path / name).write_text(f"#!/bin/sh\n{body}\n")
            (tmp_path / name).chmod(0o755)
        env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "HOME": str(tmp_path), "AWS_PROFILE": "user"} | env
        out = subprocess.run([request.param, "-c", f"source '{ROOT}/scripts/{script}' {arg}; {SHOW}; {after}"], cwd=tmp_path, env={k: v for k, v in env.items() if v is not None}, capture_output=True, text=True)
        calls = tmp_path / "calls"
        return out.stdout.strip(), calls.read_text().split() if calls.exists() else []
    run.dir = tmp_path
    return run


@pytest.mark.parametrize("answer", ["exit 254", "echo", "printf 'None\\tNone\\tNone\\n'", "printf 'ID\\tSECRET\\n'"])
def test_failed_role_leaves_no_identity(source, answer):
    shown, calls = source(aws_cli=answer, after="aws anything")
    assert shown.splitlines()[0] == NOBODY
    assert calls == ["user", "operator-role-not-assumed"]  # a later command names a profile that does not exist


def test_old_keys_and_default_profile_variables_are_dropped(source):
    shown, _ = source(aws_cli="exit 1", after='echo "${AWS_DEFAULT_PROFILE-unset}|${SM_OPERATOR_SESSION-unset}|$AWS_EC2_METADATA_DISABLED"', AWS_ACCESS_KEY_ID="OLD",
                      AWS_SECRET_ACCESS_KEY="OLD", AWS_SESSION_TOKEN="OLD", AWS_DEFAULT_PROFILE="default", SM_OPERATOR_SESSION="OLD")
    assert shown.splitlines() == [NOBODY, "unset|unset|true"]


@pytest.mark.parametrize("profile", ["default", "root", "admin", "", None])
def test_forbidden_or_missing_profile_makes_no_call(source, profile):
    assert source(AWS_PROFILE=profile) == (NOBODY, [])
    assert source("operator_profile.sh", arg=profile or "") == (NOBODY, [])


def test_terraform_failure_makes_no_call(source):
    assert source(terraform="exit 1") == (NOBODY, [])
    assert source("operator_profile.sh", arg="user", terraform="exit 1") == (NOBODY, [])
    assert source("operator_profile.sh", arg="user", terraform="true") == (NOBODY, [])  # empty role


def test_hold_file_blocks_both_scripts(source):
    (source.dir / "configs").mkdir()
    (source.dir / "configs/aws_hold.txt").write_text("hold")
    assert source() == (NOBODY, [])
    assert source("operator_profile.sh", arg="user") == (NOBODY, [])


def test_success_uses_only_the_named_profile(source):
    assert source() == ("0|unset|ID|TOKEN", ["user"])
    assert source("operator_profile.sh", arg="user", AWS_ACCESS_KEY_ID="OLD")[0] == "0|sm-operator|unset|unset"


# --- the client ---

@pytest.fixture
def clean(tmp_path, monkeypatch):
    for k in list(os.environ):
        if k.startswith(("AWS_", "SM_OPERATOR")):
            monkeypatch.delenv(k)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setattr(aws, "HOLD", tmp_path / "none")
    keys = "aws_access_key_id = testing\naws_secret_access_key = testing\n"
    (tmp_path / "credentials").write_text(f"[default]\n{keys}[admin]\n{keys}aws_session_token = testing\n")
    return monkeypatch


def refused(match="no operator role session"):
    with pytest.raises(RuntimeError, match=match):
        aws.client("sagemaker", "us-east-1")


def test_client_refuses_the_default_profile(clean):
    refused()
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        clean.setenv(k, "")  # the exact state the old script left behind
    refused()


def test_client_refuses_other_sessions_that_have_a_token(clean):
    clean.setenv("AWS_PROFILE", "admin")
    refused()
    clean.delenv("AWS_PROFILE")
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        clean.setenv(k, "SOMEONE")
    refused()
    clean.setenv("SM_OPERATOR_SESSION", "ANOTHER")
    refused()


def test_client_accepts_our_session_and_respects_the_hold(clean, tmp_path):
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "SM_OPERATOR_SESSION"):
        clean.setenv(k, "OPERATOR")
    assert aws.client("sagemaker", "us-east-1")
    (tmp_path / "hold").write_text("")
    clean.setattr(aws, "HOLD", tmp_path / "hold")
    refused("on hold")


def test_every_aws_client_goes_through_the_guard():
    """No script builds its own client or calls the AWS CLI, except the two sign-in scripts."""
    files = subprocess.run(["git", "ls-files", "*.py", "*.sh"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    found = {f for f in files if not f.startswith("tests/") and re.search(r"boto3\.(client|resource|Session)|^\s*aws [a-z0-9]+ |\$\(.*\baws [a-z0-9]+ ", (ROOT / f).read_text(), re.M)}
    assert found == {"monitoring/aws.py", "scripts/env.sh"}
