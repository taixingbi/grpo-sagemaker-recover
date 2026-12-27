"""Phase 2A tests. No AWS account and no cost: SageMaker is simulated, S3 is mocked."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from injection import records, scenarios as sc  # noqa: E402
from injection.budget import BudgetExceeded, Ledger  # noqa: E402
from injection.platform import Platform  # noqa: E402
from injection.runner import Runner, status  # noqa: E402
from monitoring import jobs  # noqa: E402
from monitoring.aws import AwsCallError  # noqa: E402
from training import checkpointing as ck, job  # noqa: E402

P, CFG = sc.load(), job.load_config()
ORDER = sc.schedule(P)


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


class FakeAWS:
    """Simulates what each scenario should look like, deciding only from the request and S3 state it is given."""
    bucket, role_arn = "b", "arn:aws:iam::123456789012:role/r"

    def __init__(self, reject_bad_path=False, crash_on=None):
        self.now, self.jobs, self.code, self.damaged, self.log = 1e9, {}, {}, set(), []
        self.reject, self.crash_on = reject_bad_path, crash_on

    running = lambda self: []  # noqa: E731
    exists = lambda self, name: name in self.jobs  # noqa: E731
    put_code = lambda self, prefix, files: self.code.update({prefix: files})  # noqa: E731
    copy_checkpoint = lambda self, a, b, step: self.log.append(("copy", a, b)) or 15  # noqa: E731
    damage_checkpoint = lambda self, run, step, offset: self.damaged.add(run) or {"offset": 1}  # noqa: E731
    restore_checkpoint = lambda self, run, step: self.damaged.discard(run) or {"removed_versions": 1}  # noqa: E731
    cleanup = lambda self, prefix: self.log.append(("cleanup", prefix)) or {"deleted": True}  # noqa: E731

    def verify_model(self, d):
        steps = int(self.jobs[d["ModelArtifacts"]["S3ModelArtifacts"].split("/")[5]]["HyperParameters"]["max_steps"])
        return {"ok": True, "problems": [], "step": steps, "eval_loss": 2.0562 if steps == 200 else 1.9}

    def submit(self, cfg, r):
        if self.crash_on == len(self.jobs):
            self.crash_on = None
            raise KeyboardInterrupt
        if self.reject and "/training/" in str(r["InputDataConfig"]):
            raise AwsCallError("create_training_job", "ValidationException", "No S3 objects found", request_id="q", http_status=400)
        self.jobs[r["TrainingJobName"]] = r

    def wait(self, name, timeout):
        r = self.jobs[name]
        run, attempt = re.search(r"([0-9a-f]{10})-a(\d)$", name).groups()
        launcher = self.code[f"inputs/{run}-{attempt}/code"]["launch.py"].decode()
        ev = lambda e, s, **k: {"event": e, "step": s, "time": self.now + 300 + s / 2, **k}  # noqa: E731
        end, sec, reason, events, ck_ = "Completed", "Completed", "", [ev("completed", 200)], []
        first = attempt == "1"
        if "/training/" in str(r["InputDataConfig"]):
            end, sec, reason, events = "Failed", "Failed", "ClientError: Data download failed: No S3 objects found", []
        elif int(r["HyperParameters"]["batch_size"]) > 16:
            rec = {"error_type": "OutOfMemoryError", "phase": "train", "step": 0, "message": "CUDA out of memory"}
            end, sec, reason, events = "Failed", "Failed", f"AlgorithmError: {json.dumps(rec)}, exit code: 1", [ev("failed", 0, error_type="OutOfMemoryError")]
        elif "child.kill" in launcher:
            end, sec, reason, events, ck_ = "Failed", "Failed", "AlgorithmError: , exit code: 137", [ev("checkpoint_saved", 50), ev("metric", 70)], [50]
        elif run in self.damaged:
            rec = {"error_type": "CheckpointError"}
            end, sec, reason = "Failed", "Failed", f"AlgorithmError: {json.dumps(rec)}, exit code: 1"
            events, ck_ = [ev("checkpoint_rejected", 0, problems=["hash mismatch: model.safetensors"]), ev("failed", 0, error_type="CheckpointError")], [150]
        elif r["StoppingCondition"]["MaxRuntimeInSeconds"] < 600:
            end, sec, events, ck_ = "Stopped", "MaxRuntimeExceeded", [ev("checkpoint_saved", 100), ev("stopped_by_sigterm", 100)], [100]
        elif not first:
            old = {x["TrainingJobName"]: x for x in self.jobs.values()}[name[:-1] + "1"] if name[:-1] + "1" in self.jobs else None
            step = 150 if any(c == ("copy", x, run) for c in self.log for x in [c[1]] if c[0] == "copy") else \
                100 if old and old["StoppingCondition"]["MaxRuntimeInSeconds"] < 600 else 50 if "child.kill" in self.code[f"inputs/{run}-1/code"]["launch.py"].decode() else 0
            events = ([ev("resume", 0, checkpoint=f"checkpoint-{step}")] if step else []) + [ev("metric", s) for s in range(step + 10, int(r["HyperParameters"]["max_steps"]) + 1, 10)]
        t = lambda x: datetime.fromtimestamp(self.now + x, timezone.utc)  # noqa: E731
        d = {"TrainingJobName": name, "TrainingJobStatus": end, "SecondaryStatus": sec, "FailureReason": reason, "ModelArtifacts": {"S3ModelArtifacts": f"s3://b/runs/{run}/{name}/model.tar.gz"}, "HyperParameters": r["HyperParameters"],
             "CreationTime": t(0), "TrainingEndTime": t(450), "TrainingTimeInSeconds": 400, "BillableTimeInSeconds": 400, "ResourceConfig": r["ResourceConfig"],
             "StoppingCondition": r["StoppingCondition"], "InputDataConfig": r["InputDataConfig"], "_events": events, "_ck": ck_,
             "SecondaryStatusTransitions": [{"Status": "Downloading", "StartTime": t(50), "EndTime": t(290)}, {"Status": "Training", "StartTime": t(290), "EndTime": t(450)}, {"Status": sec, "StartTime": t(450)}]}
        self.now += 500
        return d

    def evidence(self, d):
        return {"metadata": jobs.metadata(d), "failure": jobs.failure_evidence(d), "events": d["_events"], "instance_metrics": {},
                "logs": [{"timestamp": e["time"] * 1000, "message": json.dumps(e)} for e in d["_events"]],
                "checkpoints": [{"step": s, "sizes_ok": True, "problems": []} for s in d["_ck"]], "input_uris": {}}


def runner(tmp_path, aws, limit=8.5):
    return Runner(aws, CFG, P, tmp_path, Ledger(tmp_path / "ledger.jsonl", limit), "inputs/" + "0" * 16)


def states(r):
    return [r.load(e) for e in ORDER]


# --- design ---

def test_schedule_is_balanced_reproducible_and_opaque():
    assert ORDER == sc.schedule(P) and len(ORDER) == 30 and len({e["id"] for e in ORDER}) == 30
    assert [e["scenario"] for e in ORDER[:6]] == P["scenarios"]
    assert all(sum(e["scenario"] == s for e in ORDER) == 5 for s in P["scenarios"])
    pos = {(e["scenario"], e["repetition"]): i for i, e in enumerate(ORDER)}
    assert all(pos["C00", r] < pos["F03", r] for r in range(1, 6))


def test_requests_differ_only_by_the_injected_fault():
    base = {}
    for ep in ORDER[:6]:
        for attempt in (1, 2):
            _, r = sc.request(CFG, P, ep, attempt, bucket="b", role_arn=FakeAWS.role_arn, inputs_prefix="inputs/x")
            assert not sc.leaks(json.dumps(r)) and r["AlgorithmSpecification"]["ContainerEntrypoint"] == sc.ENTRYPOINT
            s = json.dumps(r).replace(f"{ep['id']}-a{attempt}", "J").replace(f"{ep['id']}-{attempt}", "C").replace(ep["id"], "I")
            base[ep["scenario"], attempt] = s
    normal = base["C00", 1]
    longer = normal.replace('"max_steps": "200"', '"max_steps": "800"')
    assert base["F05", 2] == longer != normal
    assert all(v == normal for (s, n), v in base.items() if (n == 2 and s != "F05") or s in {"F02", "F03"})
    assert all(base[s, 1] != normal for s in ("F01", "F04", "F05"))


def test_only_the_kill_scenario_changes_code_and_only_once():
    clean = (ROOT / "training/launch.py").read_bytes()
    for ep in ORDER:
        changed = sc.code_files(P, ep, 1)["launch.py"] != clean
        assert changed == (ep["scenario"] == "F02") and sc.code_files(P, ep, 2)["launch.py"] == clean


def test_leak_detector():
    assert sc.leaks("scenario F02 with injected fault") and not sc.leaks("default segfault afford")


# --- budget ---

def test_ledger_reserves_worst_case_and_survives_restart(tmp_path):
    f = tmp_path / "l.jsonl"
    a = Ledger(f, 1.0)
    a.reserve("a", 0.6)
    with pytest.raises(BudgetExceeded):
        a.reserve("b", 0.5)
    a.settle("a", 0.1, 100)
    a.reserve("b", 0.5)
    b = Ledger(f, 1.0)
    assert b.committed == pytest.approx(0.6) and b.settled == pytest.approx(0.1)


def test_reservation_covers_the_download_time_the_limit_ignores():
    ep = next(e for e in ORDER if e["scenario"] == "F05")
    cfg, _ = sc.request(CFG, P, ep, 1, bucket="b", role_arn=FakeAWS.role_arn, inputs_prefix="inputs/x")
    assert job.max_compute_cost(cfg) > 455 * CFG["price_usd_per_hour"] / 3600  # billed by the pilot


def test_job_past_its_reserved_time_is_stopped(monkeypatch):
    from injection import platform as pf
    aws, now, stopped = object.__new__(pf.Platform), [1000.0], []
    aws.sm = None
    start = datetime.fromtimestamp(1000, timezone.utc)
    monkeypatch.setattr(pf.time, "time", lambda: now[0])
    monkeypatch.setattr(pf.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(jobs, "describe", lambda sm, n: {"TrainingJobStatus": "Stopped" if stopped else "InProgress", "SecondaryStatus": "Downloading",
                                                         "TrainingStartTime": start, "StoppingCondition": {"MaxRuntimeInSeconds": 80}})
    monkeypatch.setattr(pf.job, "stop", lambda sm, n: stopped.append(now[0]))
    assert aws.wait("j", timeout=5000)["TrainingJobStatus"] == "Stopped"
    assert len(stopped) == 1 and 1980 < stopped[0] <= 2000


def test_runner_stops_before_exceeding_the_budget(tmp_path):
    r = runner(tmp_path, FakeAWS(), limit=1.0)
    with pytest.raises(BudgetExceeded):
        r.run_all(ORDER, ORDER)
    assert 0 < r.ledger.committed <= 1.0


def test_whole_benchmark_fits_the_budget_in_the_expected_case(tmp_path):
    r = runner(tmp_path, FakeAWS(), limit=P["budget_usd"] - P["non_compute_allowance_usd"])
    r.run_all(ORDER, ORDER)
    assert len(r.ledger.jobs) == 55 and r.ledger.settled < 5


# --- full simulated benchmark ---

@pytest.mark.parametrize("reject", [False, True])
def test_simulated_benchmark(tmp_path, reject):
    aws = FakeAWS(reject_bad_path=reject)
    r = runner(tmp_path, aws)
    r.run_all(ORDER, ORDER)
    done = states(r)
    ref = records.reference(done)
    assert ref["n"] == 5
    for st in done:
        lab, out, obs = records.label(st), records.outcome(st, ref, 0.005), records.observation(st)
        assert lab["injection_valid"]["ok"], lab
        assert not sc.leaks(json.dumps(obs)) and "123456789012" not in json.dumps(obs)
        assert out["recovered"] is (None if lab["scenario"] == "C00" else True), out
        assert "cleanup" in st["steps"]
        assert out["checks"]["eval_loss_close"] is (None if lab["scenario"] == "F05" else True)
        want = {"F02": 50, "F03": 150, "F05": 100}.get(lab["scenario"], 0)
        assert out.get("resumed_from_step", 0) == want
    # a control's checkpoint outlives the episode that depends on it
    c, f = (next(e["id"] for e in ORDER if (e["scenario"], e["repetition"]) == (s, 3)) for s in ("C00", "F03"))
    assert aws.log.index(("copy", c, f)) < aws.log.index(("cleanup", f"runs/{c}"))


def test_interrupted_controller_resumes_without_repeating_jobs(tmp_path):
    aws = FakeAWS(crash_on=4)
    with pytest.raises(KeyboardInterrupt):
        runner(tmp_path, aws).run_all(ORDER[:6], ORDER)
    r = runner(tmp_path, aws)
    r.run_all(ORDER[:6], ORDER)
    assert len(aws.jobs) == len(r.ledger.jobs) == 11 and all(s["done"] for s in states(r)[:6])


def test_fault_that_does_not_fire_is_kept_and_flagged(tmp_path):
    class NoTimeout(FakeAWS):
        def wait(self, name, timeout):
            self.jobs[name]["StoppingCondition"] = {"MaxRuntimeInSeconds": 1800}
            return super().wait(name, timeout)
    r = runner(tmp_path, NoTimeout())
    ep = ORDER[5]
    st = r.run(ep, {})
    assert status(st["attempts"]["1"]) == "Completed" and "2" not in st["attempts"] and st["notes"]
    assert not records.label(st)["injection_valid"]["ok"]


def test_unverified_model_is_not_a_recovery(tmp_path):
    aws = FakeAWS()
    r = runner(tmp_path, aws)
    r.run_all(ORDER[:1], ORDER)
    aws.verify_model = lambda d: {"ok": True, "problems": [], "step": 200, "eval_loss": 2.5}
    r.run_all(ORDER[1:2], ORDER)
    st = r.load(ORDER[1])
    assert records.outcome(st, records.reference([r.load(ORDER[0])]), 0.005)["recovered"] is False


def test_model_check_is_retried_and_always_precedes_cleanup(tmp_path):
    class Flaky(FakeAWS):
        failed = False

        def verify_model(self, d):
            uri = d["ModelArtifacts"]["S3ModelArtifacts"]
            if not self.failed:
                self.failed = True
                raise ConnectionError("network")
            time.sleep(0.01)  # slower than the simulated jobs, so checks queue up
            self.log.append(("checked", "runs/" + uri.split("/")[4]))
            return {"ok": True, "problems": [], "step": 200, "eval_loss": 2.0562}
    aws = Flaky()
    r = runner(tmp_path, aws)
    try:
        r.run_all(ORDER, ORDER)
    except ConnectionError:  # the failed check was only reached at the end: a restart repeats it, not the jobs
        r.run_all(ORDER, ORDER)
    assert len(aws.jobs) == 55
    for st in states(r):
        run = f"runs/{st['episode']['id']}"
        assert aws.log.index(("checked", run)) < aws.log.index(("cleanup", run))
        assert not any("to_verify" in a for a in st["attempts"].values())


# --- S3 damage and restore ---

def test_damage_keeps_size_and_restore_brings_back_the_original(monkeypatch, tmp_path):
    monkeypatch.setattr("monitoring.aws.HOLD", Path("/nonexistent"))
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "SM_OPERATOR_SESSION"):
        monkeypatch.setenv(k, "testing")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_CONFIG_FILE", raising=False)
    with mock_aws():
        monkeypatch.setenv("SM_OPERATOR_SESSION", os.environ["AWS_ACCESS_KEY_ID"])  # moto sets its own key
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="bkt")
        s3.put_bucket_versioning(Bucket="bkt", VersioningConfiguration={"Status": "Enabled"})
        data = os.urandom(30 << 20)
        s3.put_object(Bucket="bkt", Key="runs/c/checkpoints/checkpoint-150/model.safetensors", Body=data)
        aws = Platform(CFG, "bkt", "r")
        assert aws.copy_checkpoint("c", "e", 150) == 1
        info = aws.damage_checkpoint("e", 150, 0.37)
        read = lambda: s3.get_object(Bucket="bkt", Key="runs/e/checkpoints/checkpoint-150/model.safetensors")["Body"].read()  # noqa: E731
        bad = read()
        diff = [i for i in range(0, len(data), 4096) if data[i:i + 4096] != bad[i:i + 4096]]
        assert len(bad) == len(data) and min(diff) * 1 >= info["offset"] - 4096 and max(diff) < info["offset"] + info["bytes"]
        aws.restore_checkpoint("e", 150)
        assert read() == data
        with pytest.raises(RuntimeError):
            aws.restore_checkpoint("e", 150)  # must not delete the only good copy


# --- launcher, with a stand-in training script ---

CHILD = '''import signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
d = Path(sys.argv[0]).parent / "ml/checkpoints/checkpoint-50"; d.mkdir(parents=True)
if MODE == "exit": sys.exit(3)
(d / "integrity.json").write_text("{}"); print("ready", flush=True); time.sleep(60)
'''


@pytest.mark.parametrize("mode, launcher, action, code", [
    ("exit", None, None, 3), ("run", None, signal.SIGTERM, 143), ("run", (50, 0.5), None, 137)])
def test_launcher_exit_codes(tmp_path, mode, launcher, action, code):
    (tmp_path / "launch.py").write_text(sc.killing_launcher(*launcher) if launcher else (ROOT / "training/launch.py").read_text())
    (tmp_path / "train.py").write_text(f"MODE = {mode!r}\n" + CHILD)
    p = subprocess.Popen([sys.executable, str(tmp_path / "launch.py")], stdout=subprocess.PIPE, text=True, env=os.environ | {"ML_ROOT": str(tmp_path / "ml")})
    if action:
        assert p.stdout.readline() == "ready\n"
        p.send_signal(action)
    out, _ = p.communicate(timeout=30)
    assert p.returncode == code and not sc.leaks(out)
