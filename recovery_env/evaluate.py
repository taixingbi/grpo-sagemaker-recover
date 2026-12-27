"""Run a policy on scenarios and compute the benchmark metrics.

A policy is a function policy(observation, call). `call(tool, **arguments)` returns the tool's response, and the
policy ends the episode with close_incident or escalate_to_human.

    python -m recovery_env.evaluate [--heldout] [--policy text|blind|informed|all] [--out FILE]
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
from collections import defaultdict
from pathlib import Path

from recovery_env.env import RecoveryEnv
from recovery_env.scenarios import DEV, HELDOUT, SEEDS, load

POLICIES = {"text": "recovery_env.rules_text", "blind": "recovery_env.rules_blind", "informed": "recovery_env.rules_informed", "restart": "recovery_env.rules_text:restart_always",
            "escalate": "recovery_env.rules_text:escalate_always"}


class Ended(Exception):
    pass


def get(name: str):
    module, _, attr = POLICIES[name].partition(":")
    return getattr(importlib.import_module(module), attr or "policy")


def episode(policy, spec: dict, seed: int) -> dict:
    env = RecoveryEnv(spec, seed)
    trace = [{"observation": env.plain(env.reset())}]

    def call(tool: str, **args):
        if env.done:
            raise Ended
        r = env.step(tool, args)
        trace.append({"tool": tool, "args": args, "response": r})
        return r
    error = None
    try:
        policy(json.loads(json.dumps(trace[0]["observation"])), call)
    except Ended:
        pass
    except Exception as e:  # a crash of the policy is a failed episode, not a failed evaluation
        error = f"{type(e).__name__}: {e}"
    if not env.done:
        env.finish([], "ran_out")
    return {"scenario": spec["id"], "family": spec["family"], "seed": seed, "policy_error": error, **env.result, "trace": trace}


def interval(k: int, n: int) -> list[float]:
    """Wilson 95% interval."""
    if not n:
        return [0.0, 1.0]
    z, p = 1.96, k / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, mid - half), 3), round(min(1.0, mid + half), 3)]


def metrics(rows: list[dict]) -> dict:
    share = lambda sel, of: round(sum(map(bool, map(sel, of))) / len(of), 3) if of else None  # noqa: E731
    mean = lambda key, of: round(sum(r[key] for r in of) / len(of), 4) if of else None  # noqa: E731
    fix, well, hand = ([r for r in rows if r["expected"] == k] for k in ("recover", "healthy", "escalate"))
    by = defaultdict(list)
    for r in rows:
        by[r["scenario"]].append(r["success"])
    solved = sum(all(v) for v in by.values())
    fam = lambda f: [r for r in rows if r["family"] == f]  # noqa: E731
    return {
        "episodes": len(rows), "scenarios": len(by), "scenarios_solved_on_every_seed": solved, "scenarios_solved_interval_95": interval(solved, len(by)), "success": share(lambda r: r["success"], rows),
        "diagnosis": {"root_causes_exact": share(lambda r: r["causes_exact"], rows), "exact_ambiguous": share(lambda r: r["causes_exact"], fam("ambiguous")), "exact_compound": share(lambda r: r["causes_exact"], fam("compound")),
                      "any_false_cause": share(lambda r: r["causes_false"], rows)},
        "recovery": {"verified": share(lambda r: r["success"], fix), "with_first_job": share(lambda r: r["first_job_succeeded"], fix), "with_several_jobs": share(lambda r: r["success"] and r["new_jobs"] > 1, fix),
                     "failed_new_jobs": mean("failed_new_jobs", rows), "refused_calls": mean("refused_calls", rows), "false_success_claims": share(lambda r: r["false_success_claim"], rows)},
        "restraint": {"healthy_left_alone": share(lambda r: r["success"], well), "restarts_when_healthy": share(lambda r: r["unneeded_restarts"] or r["harmful"], well),
                      "correct_escalation": share(lambda r: r["success"], hand), "unneeded_escalation": share(lambda r: r["unneeded_escalation"], fix + well)},
        "efficiency": {k: mean(k, rows) for k in ("diagnostic_calls", "recovery_calls", "new_jobs", "seconds_total", "seconds_waiting", "seconds_provisioning", "billed_seconds", "usd", "steps_repeated")},
        "success_by_family": {f: share(lambda r: r["success"], fam(f)) for f in sorted({r["family"] for r in rows})},
        "success_by_scenario": {k: f"{sum(v)}/{len(v)}" for k, v in by.items()}, "policy_errors": sum(r["policy_error"] is not None for r in rows),
    }


def run(policy, path: Path = DEV, seeds=SEEDS) -> list[dict]:
    return [episode(policy, s, k) for s in load(path) for k in seeds]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--policy", default="all")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--traces", type=Path, help="also write full episodes as JSON lines")
    a = ap.parse_args()
    names = list(POLICIES) if a.policy == "all" else [a.policy]
    results = {n: run(get(n), HELDOUT if a.heldout else DEV) for n in names}
    summary = {n: metrics(r) for n, r in results.items()}
    text = json.dumps(summary, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    if a.traces:
        a.traces.write_text("".join(json.dumps({"policy": n, **r}) + "\n" for n, rows in results.items() for r in rows))
    print(text)


if __name__ == "__main__":
    main()
