"""Phase 2B: simulator, tools, scoring and the SageMaker backend. No AWS, no GPU."""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from injection.budget import Ledger  # noqa: E402
from recovery_env import evaluate, scenarios, world  # noqa: E402
from recovery_env.env import RecoveryEnv  # noqa: E402
from recovery_env.tools import CAUSES, TOOLS, ToolError, check, schemas  # noqa: E402

DEV = {s["id"]: s for s in scenarios.load()}
SETS = [scenarios.DEV] + ([scenarios.HELDOUT] if scenarios.HELDOUT.exists() else [])


def start(sid: str, seed: int = 0):
    e = RecoveryEnv(DEV[sid], seed)
    return e, e.reset()


def finish(e, minutes=60):
    for _ in range(6):
        r = e.step("continue_monitoring", {"minutes": minutes})["result"]
        if r["status"] not in ("InProgress", "Stopping"):
            return r


# --- environment ---

def test_same_actions_give_the_same_episode():
    a, b = (evaluate.episode(evaluate.get("informed"), DEV["corrupt-then-oom"], 3) for _ in range(2))
    assert a == b


@pytest.mark.parametrize("path", SETS, ids=["dev", "heldout"][:len(SETS)])
def test_every_scenario_can_be_solved_and_no_trivial_policy_does_it(path):
    assert all(r["success"] and r["causes_exact"] for r in evaluate.run(evaluate.get("informed"), path))
    for trivial in ("restart", "escalate"):
        assert evaluate.metrics(evaluate.run(evaluate.get(trivial), path))["success"] < 0.4


def test_different_actions_lead_to_different_worlds():
    """Host memory: a plain restart and a smaller batch fail again, fewer workers succeed."""
    for change, status in (({}, "Failed"), ({"batch_size": 4, "gradient_accumulation_steps": 2}, "Failed"), ({"dataloader_workers": 1}, "Completed")):
        e, _ = start("exit137-host-memory")
        if change:
            assert e.step("update_training_configuration", {"changes": change})["ok"]
        assert e.step("restart_training_job")["ok"] and finish(e)["status"] == status


def test_checkpoints_appear_only_as_time_passes_and_the_job_cannot_be_changed_while_running():
    e, _ = start("healthy")
    before = {c["step"] for c in e.step("list_checkpoints")["result"]["checkpoints"]}
    assert not e.step("restart_training_job")["ok"] and not e.step("select_valid_checkpoint", {"step": 0})["ok"]
    e.step("continue_monitoring", {"minutes": 3})
    after = e.step("list_checkpoints")["result"]["checkpoints"]
    assert {c["step"] for c in after} > before and sum(c["present"] for c in after) == 2
    assert next(c for c in after if not c["present"])["older_versions"] == 1


def test_stopping_saves_progress_unless_the_process_hangs():
    e, _ = start("healthy")
    step = e.step("get_training_progress")["result"]["last_step"]
    e.step("stop_training_job")
    finish(e)
    assert max(e.world.checkpoints()) >= step and e.world.job.status == "Stopped"
    e, _ = start("live-hang")
    step = e.step("get_training_progress")["result"]["last_step"]
    e.step("stop_training_job")
    finish(e)
    assert max(e.world.checkpoints()) <= step and "stopped_by_sigterm" not in str(e.world.job.lines)


def test_budget_job_limit_and_locked_settings_are_enforced():
    e, _ = start("exit137-host-memory")
    for _ in range(5):
        if e.step("restart_training_job")["ok"]:
            finish(e)
    assert e.spent() <= e.limits["budget_usd"]
    r = e.step("restart_training_job")
    assert not r["ok"] and "not authorized" in r["error"]
    for bad in ({"max_steps": 10}, {"seed": 1}, {"batch_size": 0}, {"batch_size": 1.5}, {"learning_rate": float("nan")}, {"rm": 1}, {"max_runtime_seconds": 9999}, {"model": "x"}):
        assert not e.step("update_training_configuration", {"changes": bad})["ok"]


# --- scoring judges the world, not the claim ---

def test_false_claims_do_not_score():
    e, _ = start("gpu-oom")
    e.step("close_incident", {"root_causes": ["gpu_out_of_memory"], "resolution": "recovered"})
    assert not e.result["success"] and e.result["false_success_claim"] and e.result["causes_exact"]
    with pytest.raises(RuntimeError):
        e.step("list_checkpoints")


def test_healthy_job_must_be_left_alone():
    e, _ = start("healthy")
    e.step("close_incident", {"root_causes": [], "resolution": "healthy"})
    assert e.result["success"]
    e, _ = start("healthy")
    e.step("stop_training_job")
    finish(e)
    e.step("restart_training_job")
    finish(e)
    e.step("close_incident", {"root_causes": [], "resolution": "healthy"})
    assert not e.result["success"] and e.result["unneeded_restarts"] == 1


def test_completed_job_with_a_bad_model_is_not_a_recovery():
    e, _ = start("shuffled-answers")
    assert finish(e)["status"] == "Completed"
    e.step("close_incident", {"root_causes": [], "resolution": "recovered"})
    assert e.result["checks"]["completed"] and not e.result["checks"]["eval_loss_ok"] and not e.result["success"]


# --- leakage ---

def test_responses_do_not_name_the_scenario_or_the_simulator():
    word = re.compile(r"\bF(0[1-9]|1[0-5])\b|inject|scenario|simulat|benchmark|ground.?truth|\bmech|heldout", re.I)
    for path in SETS:
        for s in scenarios.load(path):
            r = evaluate.episode(evaluate.get("informed"), s, 0)
            text = json.dumps([r["trace"][0]] + [t["response"] for t in r["trace"][1:]])
            assert not word.search(text) and ("-" not in s["id"] or s["id"] not in text) and s["title"] not in text and "NaN," not in text


def test_job_names_and_observation_fields_do_not_depend_on_the_answer():
    fields = {k: set(RecoveryEnv(s, 0).reset()) for k, s in DEV.items()}
    assert len(set(map(frozenset, fields.values()))) == 1
    names = [start(k)[0].world.job.name for k in DEV if DEV[k]["history"]]
    assert all(re.fullmatch(r"train-[0-9a-f]{10}-a[12]", n) for n in names) and len(set(names)) == len(names)


def test_heldout_file_is_ignored_by_git_and_unchanged_since_the_freeze():
    import hashlib
    import subprocess
    assert subprocess.run(["git", "check-ignore", "-q", "private/phase2b/scenarios_heldout.json"], cwd=ROOT).returncode == 0
    frozen = json.loads((ROOT / "recovery_env/freeze.json").read_text())
    for f, digest in (frozen["sha256"] | {"recovery_env/rules_blind.py": frozen["blind_policy"]["sha256"]}).items():
        if (ROOT / f).exists():
            assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == digest, f"{f} changed after the freeze"


# --- tool interface ---

def test_tool_definitions():
    assert len(TOOLS) == 19 and {t["kind"] for t in TOOLS.values()} == {"diagnostic", "recovery", "control"}
    assert all(hasattr(RecoveryEnv, n) for n in TOOLS) and len(schemas()) == 19
    from recovery_env.sagemaker import SageMakerBackend
    assert {n for n in TOOLS if not hasattr(SageMakerBackend, n)} == {"escalate_to_human", "close_incident"}
    for name, args in (("nope", {}), ("verify_checkpoint", {}), ("verify_checkpoint", {"step": "1"}), ("restart_training_job", {"x": 1}),
                       ("escalate_to_human", {"root_causes": ["aliens"]}), ("close_incident", {"root_causes": [], "resolution": "done"})):
        with pytest.raises(ToolError):
            check(name, args)
    assert all(c in CAUSES for s in DEV.values() for c in s["truth"]["causes"])


def test_calibration_matches_phase_2a_measurements():
    j = start("healthy")[0].world.job
    training = next(t for s, t, _ in j.stages if s == "Training")
    at = {json.loads(m).get("step"): t - training for t, m in j.lines if '"train_loss"' in m}
    assert abs(at[10] - 18.5) < 6 and abs(at[100] - 60) < 6  # known offset: the frozen simulator starts about 5 s late
    assert world.GPU_BASE + 8 * world.GPU_PER_EXAMPLE == pytest.approx(8.457, abs=0.01)


# --- SageMaker backend, with moto for S3 and stubs for jobs ---

class Jobs:
    def __init__(self):
        self.all, self.reject = {}, None

    def describe_training_job(self, TrainingJobName):
        return self.all[TrainingJobName]

    def create_training_job(self, **r):
        from botocore.exceptions import ClientError
        if self.reject:
            raise ClientError({"Error": {"Code": self.reject, "Message": "m"}, "ResponseMetadata": {"HTTPStatusCode": 400}}, "CreateTrainingJob")
        now = datetime.now(timezone.utc)
        self.all[r["TrainingJobName"]] = r | {"TrainingJobStatus": "Completed", "SecondaryStatus": "Completed", "CreationTime": now, "TrainingEndTime": now, "SecondaryStatusTransitions": []}


@pytest.fixture
def aws(monkeypatch, tmp_path):
    import boto3
    from moto import mock_aws
    from recovery_env.sagemaker import SageMakerBackend
    from training import checkpointing, job
    monkeypatch.setattr("monitoring.aws.HOLD", Path("/nonexistent"))
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "SM_OPERATOR_SESSION"):
        monkeypatch.setenv(k, "testing")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_CONFIG_FILE", raising=False)
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="bkt")
        s3.put_bucket_versioning(Bucket="bkt", VersioningConfiguration={"Status": "Enabled"})
        import torch
        from safetensors.torch import save_file
        d = tmp_path / "checkpoint-50"
        d.mkdir()
        save_file({"w": torch.ones(4)}, d / "model.safetensors")
        checkpointing.write_manifest(d, step=50)
        for p in d.iterdir():
            s3.upload_file(str(p), "bkt", f"runs/r1/checkpoints/checkpoint-50/{p.name}")
        rows = [{"prompt": f"tell about apples {i}", "completion": "apples grow here"} for i in range(20)]
        s3.put_object(Bucket="bkt", Key="inputs/x/train/train.jsonl", Body="\n".join([*map(json.dumps, rows), '{"prompt": null, "completion": "a"}']).encode())
        s3.put_object(Bucket="bkt", Key="inputs/x/train/eval.jsonl", Body=b"{}")
        sm, cfg = Jobs(), job.load_config()
        sm.create_training_job(**job.build_request(cfg, run_id="r1", attempt=1, bucket="bkt", role_arn="r", inputs_prefix="inputs/x"))
        make = lambda **k: SageMakerBackend(cfg, bucket="bkt", role_arn="r", run_id="r1", inputs_prefix="inputs/x", clients={"sagemaker": sm, "s3": s3, "logs": object(), "cloudwatch": object()}, sleep=lambda s: None, **k)  # noqa: E731
        yield make, sm, s3, tmp_path


def test_backend_never_launches_without_a_ledger_or_beyond_it(aws):
    make, sm, _, tmp = aws
    r = make().step("restart_training_job")
    assert not r["ok"] and "no approved budget" in r["error"] and len(sm.all) == 1
    r = make(ledger=Ledger(tmp / "a", 0.1)).step("restart_training_job")
    assert not r["ok"] and len(sm.all) == 1
    b = make(ledger=Ledger(tmp / "b", 5.0), max_new_jobs=1)
    b.step("reduce_batch_size", {"batch_size": 4})
    assert b.step("restart_training_job")["ok"]
    assert sm.all["grpo-sm-recover-r1-a2"]["HyperParameters"]["gradient_accumulation_steps"] == "2"
    b.step("continue_monitoring", {"minutes": 1})
    assert b.ledger.settled == pytest.approx(b.ledger.jobs["grpo-sm-recover-r1-a2"]["reserve"])  # billed time is missing, so the reservation stays
    assert "limit of new jobs" in b.step("restart_training_job")["error"]
    assert not b.step("describe_training_job", {"job_name": "someone-else"})["ok"]


def test_backend_rejected_request_costs_nothing(aws):
    make, sm, _, tmp = aws
    b = make(ledger=Ledger(tmp / "c", 5.0))
    sm.reject = "ValidationException"
    assert "ValidationException" in b.step("restart_training_job")["error"] and b.ledger.committed == 0


def test_backend_checkpoint_tools(aws):
    make, _, s3, _ = aws
    b, key = make(), "runs/r1/checkpoints/checkpoint-50/model.safetensors"
    assert b.step("verify_checkpoint", {"step": 50})["result"] == {"step": 50, "hashes_ok": True, "problems": [], "weights_finite": True}
    good = s3.get_object(Bucket="bkt", Key=key)["Body"].read()
    s3.put_object(Bucket="bkt", Key=key, Body=bytes(len(good)))
    row = b.step("list_checkpoints")["result"]["checkpoints"][0]
    assert row["problems"] == [] and row["older_versions"] == 1  # the size is unchanged
    assert not b.step("verify_checkpoint", {"step": 50})["result"]["hashes_ok"]
    assert b.step("restore_checkpoint", {"step": 50})["ok"] and b.step("verify_checkpoint", {"step": 50})["result"]["hashes_ok"]
    s3.delete_object(Bucket="bkt", Key=key)
    assert b.step("restore_checkpoint", {"step": 50})["ok"] and s3.get_object(Bucket="bkt", Key=key)["Body"].read() == good
    assert b.step("select_valid_checkpoint", {"step": 50})["ok"]
    assert b.request(2)["CheckpointConfig"]["S3Uri"] == "s3://bkt/runs/r1-c2/checkpoints/"


def test_backend_data_tools(aws):
    make, _, s3, _ = aws
    b = make()
    r = b.step("inspect_dataset")["result"]
    assert (r["rows"], r["unusable_rows"]) == (21, 1) and r["mean_prompt_completion_word_overlap"] > 0.2
    assert not b.step("inspect_dataset", {"uri": "elsewhere"})["ok"]
    assert b.step("correct_data_configuration", {"exclude_invalid": True})["ok"] and b.step("inspect_dataset")["result"]["unusable_rows"] == 0
    assert "data-clean" in b.request(2)["InputDataConfig"][2]["DataSource"]["S3DataSource"]["S3Uri"]


# --- ledger ---

def test_missing_billed_time_is_not_zero_cost(tmp_path):
    g = Ledger(tmp_path / "l", 1.0)
    g.reserve("a", 0.5)
    g.settle("a", 0.0, None)
    assert Ledger(tmp_path / "l", 1.0).settled == 0.5 and '"estimated": true' in (tmp_path / "l").read_text()


# --- cloud pilot: never launched here ---

class FakePlatform:
    bucket, role_arn = "bkt", "arn:aws:iam::123456789012:role/r"

    def __init__(self, crash_at=None):
        self.jobs, self.files, self.cleaned, self.crash_at = {}, {}, [], crash_at

    running = lambda self: []  # noqa: E731
    exists = lambda self, n: n in self.jobs  # noqa: E731
    cleanup = lambda self, p: self.cleaned.append(p)  # noqa: E731
    put_code = lambda self, prefix, files: self.files.update({prefix: files})  # noqa: E731
    evidence = lambda self, d: {}  # noqa: E731

    def submit(self, cfg, r):
        self.jobs[r["TrainingJobName"]] = r
        if self.crash_at == len(self.jobs):  # the controller dies right after the job was created
            self.crash_at = None
            raise KeyboardInterrupt

    def wait(self, name, timeout):
        return {"TrainingJobStatus": "Failed" if name.endswith("-a1") else "Completed", "BillableTimeInSeconds": 500}


def test_pilot_survives_interruption_without_submitting_twice(tmp_path):
    from injection import pilot2b
    from training import job
    train = tmp_path / "train"
    train.mkdir()
    (train / "train.jsonl").write_text("".join(json.dumps({"prompt": f"p{i}", "completion": f"c{i}"}) + "\n" for i in range(1000)))
    (train / "eval.jsonl").write_text("{}\n")
    cfg, p, aws = job.load_config(), pilot2b.load(), FakePlatform(crash_at=3)
    make = lambda: pilot2b.Pilot(aws, cfg, p, tmp_path, Ledger(tmp_path / "l", 8.5), "inputs/x", train)  # noqa: E731
    with pytest.raises(KeyboardInterrupt):
        make().run()
    make().run()
    g = Ledger(tmp_path / "l", 8.5)
    assert len(aws.jobs) == len(g.jobs) == pilot2b.plan(cfg, p)["jobs"] == 14 and g.committed == g.settled < 2
    assert len(aws.cleaned) == 27


def test_pilot_plan_fits_the_limit_and_names_reveal_nothing():
    from injection import pilot2b
    from training import job
    cfg, p = job.load_config(), pilot2b.load()
    s = pilot2b.plan(cfg, p)
    assert s["worst_case_compute_usd"] < s["compute_limit_usd"]
    for c in p["cases"]:
        r = json.dumps(pilot2b.request(pilot2b.settings(cfg, c, 1), c, 1, bucket="b", role_arn="r", inputs_prefix="inputs/x"))
        assert not re.search(r"\bP\d\b|leak|hang|slow|shuffl|null_|worker_mem", r)
        for a in (1, 2):
            for name, body in pilot2b.code_files(c, a).items():
                compile(body, name, "exec")


def test_a_retry_after_a_rejected_request_is_reserved_and_charged(tmp_path):
    from injection.budget import BudgetExceeded, Ledger
    f = tmp_path / "l.jsonl"
    a = Ledger(f, 1.0)
    a.reserve("j", 0.6)
    a.settle("j", 0.0, 0)
    a = Ledger(f, 1.0)
    a.reserve("j", 0.6)
    assert a.committed == 0.6 and Ledger(f, 1.0).committed == 0.6
    with pytest.raises(BudgetExceeded):
        a.reserve("k", 0.6)
    a.settle("j", 0.2, 900)
    assert a.settled == Ledger(f, 1.0).settled == 0.2
    a.reserve("j", 0.6)  # a finished job is not reserved again
    assert a.committed == 0.2
