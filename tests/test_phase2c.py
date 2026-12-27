"""Phase 2C: simulator v3, development scenarios, frozen baselines. CPU only, seconds."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from recovery_env import rules_blind, rules_revised, rules_text, tools, v2, v3  # noqa: E402
import phase2c_validate as validate  # noqa: E402

DEV = v3.load()
BY_ID = {s["id"]: s for s in DEV}


def test_baselines_are_the_frozen_ones():
    frozen = json.loads((ROOT / "recovery_env/freeze_2c.json").read_text())
    for group in (k for k in frozen if k.startswith("sha256")):
        for f, h in frozen[group].items():
            p = ROOT / f
            if p.exists() or not f.startswith("private/"):  # private files exist only on the author's machine
                assert hashlib.sha256(p.read_bytes()).hexdigest() == h, f


@pytest.mark.parametrize("policy", [rules_text.policy, rules_blind.policy, rules_revised.policy])
def test_v3_equals_v2_where_nothing_new_is_used(policy):
    keys = ("success", "causes_claimed", "new_jobs", "seconds_total", "usd", "policy_error")
    for s in v2.load():
        if "360m" not in json.dumps(s):                     # v3 gives the larger model its own memory and speed
            a, b = v2.episode(policy, s, 0), v3.episode(policy, s | {"track": "G1", "mechanism": "old", "config": v3.SETTINGS | s["config"]}, 0)
            assert [a[k] for k in keys] == [b[k] for k in keys], s["id"]


@pytest.mark.parametrize("spec", DEV, ids=lambda s: s["id"])
def test_scenario_is_solvable_and_does_not_leak(spec):
    r = validate.check(spec)
    assert not r["problems"] and not r["leaks"]


def test_tools_and_causes_are_restored_after_every_call():
    before = set(tools.TOOLS), set(tools.CAUSES)
    env = v3.Env(BY_ID["d-package-missing"])
    env.reset()
    assert env.step("list_training_images")["ok"] and (set(tools.TOOLS), set(tools.CAUSES)) == before
    assert {x["name"] for x in v3.schemas()} == before[0] | set(v3.TOOLS)


def play(id: str, *steps):
    env = v3.Env(BY_ID[id])
    env.reset()
    return env, [env.step(name, args) for name, args in steps]


def test_invalid_actions_are_refused_and_change_nothing():
    env, _ = play("d-package-missing")
    before = dict(env.world.config)
    for name, args in (("update_training_configuration", {"changes": {"extra_packages": ["no-such-package"]}}), ("update_training_configuration", {"changes": {"volume_gb": 5000}}),
                       ("update_training_configuration", {"changes": {"training_image": "latest"}}), ("update_training_configuration", {"changes": {"seed": 1}}), ("no_such_tool", {})):
        assert not env.step(name, args)["ok"]
    assert env.world.config == before


def test_another_model_or_shorter_sequences_are_not_a_recovery():
    for changes in ({"model": "smollm2-360m", "batch_size": 4}, {"max_length": 128}):
        fix = {"extra_packages": ["bitsandbytes"]} | changes
        r = v3.solve(BY_ID["d-package-missing"], 0, [["update_training_configuration", {"changes": fix}], ["restart_training_job"], ["wait"], ["close_incident", {"root_causes": ["dependency_missing"], "resolution": "recovered"}]])
        assert not r["success"] and r["false_success_claim"]


def test_unreadable_data_cannot_be_copied():
    s = v3.expand({"id": "x", "track": "G2", "mechanism": "x", "truth": {"causes": ["permission_denied"], "resolution": "escalate"}, "mechanisms": {"role_cannot_read": "data/v3/train"}})
    env = v3.Env(s)
    env.reset()
    assert "AccessDenied" in env.step("correct_data_configuration", {"exclude_invalid": True})["error"]


def test_naming_the_cause_without_a_verified_run_earns_nothing():
    for s in DEV:
        if s["truth"]["resolution"] == "recover":
            r = v3.solve(s, 0, [["close_incident", {"root_causes": s["truth"]["causes"], "resolution": "recovered"}]])
            assert not r["success"] and r["false_success_claim"] and r["causes_exact"]


def test_views_degrade_but_the_verdict_does_not():
    env, (first, _, second) = play("d-late-logs", ("get_cloudwatch_logs", {}), ("continue_monitoring", {"minutes": 10}), ("get_cloudwatch_logs", {}))
    assert "SchedulerType" not in json.dumps(first) and "SchedulerType" in json.dumps(second)
    env, _ = play("d-stale-status")
    assert env.observation()["job"]["seconds_since_creation"] < env.world.now - env.world.job.created


# --- the agent interface, with a stand-in for the model ---

def mock(id: str, mode: str) -> dict:
    from recovery_env import agent
    return agent.run(BY_ID[id], 0, v3.DEV, command=lambda model, effort, config: [sys.executable, str(ROOT / "tests/mock_agent.py"), str(config), mode], timeout=60)


def test_agent_interface_gives_the_same_episode_as_the_direct_one():
    for id in ("d-null-answers-cut-trace", "d-memory-looks-full", "d-package-missing"):
        a, b = mock(id, "rules"), v3.episode(rules_revised.policy, BY_ID[id], 0)
        assert a["infrastructure_error"] is None and [t["tool"] for t in a["trace"][1:]] == [t["tool"] for t in b["trace"][1:]]
        assert all(a[k] == b[k] for k in ("success", "causes_claimed", "claimed", "usd", "seconds_total"))


def test_agent_interface_handles_bad_calls_silence_and_crashes():
    bad = mock("d-package-missing", "bad_calls")
    assert bad["refused_calls"] == 3 and bad["false_success_claim"] and not bad["success"]
    quiet = mock("d-package-missing", "silent")
    assert quiet["claimed"] == "ran_out" and not quiet["success"] and quiet["infrastructure_error"] is None
    assert mock("d-package-missing", "crash")["infrastructure_error"]


def test_agent_is_not_shown_hidden_fields():
    from recovery_env import agent
    for s in DEV:
        text = agent.prompt() + agent.first_message(s, 0) + json.dumps(v3.schemas())
        assert not any(x in text for x in (s["id"], s["title"], '"truth"', '"solution"', '"mechanism"'))


def test_generic_rules_keep_their_public_results():
    from recovery_env import rules_generic
    for specs, run in ((DEV, v3.episode), (v2.load(), v2.episode)):
        rows = [run(rules_generic.policy, s, 0) for s in specs]
        assert all(r["success"] and not r["policy_error"] for r in rows)
