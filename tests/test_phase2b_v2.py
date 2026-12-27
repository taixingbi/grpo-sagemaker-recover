"""Simulator v2: real messages, ablation layers, new scenarios and the second freeze. No AWS, no GPU."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery_env import evaluate, v2  # noqa: E402

NEW = {s["id"]: s for s in v2.load(v2.PUBLIC)}
ALL = {s["id"]: s for s in v2.load()}
PATHS = [v2.PUBLIC] + ([v2.HELDOUT] if v2.HELDOUT.exists() else [])
LEAK = re.compile(r"\bF(0[1-9]|1[0-5])\b|inject|scenario|simulat|benchmark|ground.?truth|\bmech|held.?out|\bpilot\b|\[[MLA]\]|/Users/|train_main", re.I)


def first(sid: str, **kw):
    e = v2.Env(ALL[sid], 0, **kw)
    return e, e.reset()


@pytest.mark.parametrize("path", PATHS, ids=["public", "heldout"][:len(PATHS)])
def test_every_new_scenario_is_solved_by_its_own_solution(path):
    for s in v2.load(path):
        for seed in v2.SEEDS:
            r = v2.solve(s, seed)
            assert r["success"] and r["causes_exact"], (s["id"], seed)


def test_with_all_layers_off_v2_gives_exactly_the_v1_episode():
    for sid in ("exit137-host-memory", "slow-compute", "corrupt-then-oom", "healthy"):
        for policy in ("blind", "text"):
            assert v2.episode(evaluate.get(policy), ALL[sid], 1, layers=()) == evaluate.episode(evaluate.get(policy), ALL[sid], 1)


def test_layers_change_what_is_seen_and_not_what_happens():
    for sid in ALL:
        a, b = v2.Env(ALL[sid], 2), v2.Env(ALL[sid], 2, layers=())
        a.reset(), b.reset()
        if a.world.jobs:
            assert (a.world.job.status, a.world.job.end, len(a.world.job.saves)) == (b.world.job.status, b.world.job.end, len(b.world.job.saves))


def test_memory_deaths_use_the_measured_text_and_outside_kills_do_not():
    e, obs = first("memory-workers-at-start")
    assert obs["job"]["failure_reason"].startswith("ClientError: Please use an instance type with more memory")
    logs = [x["message"] for x in e.step("get_cloudwatch_logs")["result"]["lines"]]
    assert re.match(r"RuntimeError: DataLoader worker \(pid \d+\) is killed by signal: Killed", logs[-1]) and "resume_from_checkpoint" in logs[-2]
    e, obs = first("memory-leak")
    assert obs["job"]["failure_reason"].startswith("ClientError") and not any("Traceback" in x["message"] for x in e.step("get_cloudwatch_logs")["result"]["lines"])
    assert first("exit137-kill")[1]["job"]["failure_reason"] == "AlgorithmError: , exit code: 137"


def test_metric_readings_are_repeatable_and_start_with_training():
    e, _ = first("healthy")
    a = e.step("get_resource_utilization")["result"]["GPUUtilization"]
    e.step("continue_monitoring", {"minutes": 4})
    b = e.step("get_resource_utilization")["result"]["GPUUtilization"]
    assert a and b[:len(a)] == a and len(b) > len(a)


def test_messages_have_a_source_and_nothing_private():
    for k, v in v2.MESSAGES.items():
        assert v["source"] in ("measured", "local"), k
    text = json.dumps([{a: b for a, b in v.items() if a != "job"} for v in v2.MESSAGES.values()])  # "job" is a source note, never shown
    assert not LEAK.search(text) and not re.search(r"(?<!\d)\d{12}(?!\d)|grpo-sm", text)


@pytest.mark.parametrize("path", PATHS, ids=["public", "heldout"][:len(PATHS)])
def test_responses_do_not_leak(path):
    for s in v2.load(path):
        r = v2.episode(evaluate.get("blind"), s, 0)
        text = json.dumps([r["trace"][0]] + [t["response"] for t in r["trace"][1:]])
        assert not LEAK.search(text) and s["id"] not in text and s["title"] not in text and "NaN," not in text, s["id"]


def test_frozen_files_are_unchanged_and_the_private_set_is_ignored_by_git():
    frozen = json.loads((ROOT / "recovery_env/freeze_v2.json").read_text())
    for f, digest in (frozen["sha256"] | frozen["sha256_before_scoring"]).items():
        if (ROOT / f).exists():
            assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == digest, f"{f} changed after the freeze"
    assert subprocess.run(["git", "check-ignore", "-q", "private/phase2b_v2/scenarios_heldout.json"], cwd=ROOT).returncode == 0
