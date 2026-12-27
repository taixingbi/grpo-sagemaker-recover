"""Check Phase 2C scenarios without judging any method: oracle, escalation, shortcuts, leaks, duplicates.

    python scripts/phase2c_validate.py [--heldout] [--file F] [--quiet]     seconds

Every scenario: its own solution must succeed on every seed; blind policies show which ones need no diagnosis.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery_env import tools, v3  # noqa: E402

DIAGNOSTIC = [n for n, t in (tools.TOOLS | v3.TOOLS).items() if t["kind"] == "diagnostic"]


def restart_only(obs, call):
    """No diagnosis: start again up to three times, accept whatever completes."""
    for _ in range(3):
        if call("restart_training_job")["ok"]:
            while (r := call("continue_monitoring", minutes=60)["result"])["status"] in ("InProgress", "Stopping"):
                pass
            if r["status"] == "Completed":
                return call("close_incident", root_causes=[], resolution="recovered")
        else:
            call("continue_monitoring", minutes=60)
    call("escalate_to_human", root_causes=[])


def wait_only(obs, call):
    while obs["job"] and call("continue_monitoring", minutes=60)["result"]["status"] in ("InProgress", "Stopping"):
        pass
    call("close_incident", root_causes=[], resolution="healthy")


def hand_over(obs, call):
    call("escalate_to_human", root_causes=[])


def everything_seen(spec: dict, seed: int) -> str:
    """All that the read-only tools show at the start and after waiting."""
    env = v3.Env(spec, seed)
    seen = [json.dumps(env.plain(env.reset()))]
    for _ in range(2):
        for name in DIAGNOSTIC:
            args = {"job_name": env.world.job.name, "limit": 200} if name == "get_cloudwatch_logs" and env.world.jobs else {"step": max(env.world.checkpoints(), default=0)} if name == "verify_checkpoint" else {}
            seen.append(json.dumps(env.step(name, args)))
        env.step("continue_monitoring", {"minutes": 60})
    return "\n".join(seen)


def check(spec: dict) -> dict:
    out = {"id": spec["id"], "track": spec["track"], "mechanism": spec["mechanism"], "expected": spec["truth"]["resolution"], "problems": []}
    want = spec["truth"]["resolution"]
    names = tools.CAUSES | v3.CAUSES
    for cs in [spec["truth"]["causes"], *spec["truth"].get("also_accepted", [])]:
        out["problems"] += [f"unknown cause {c}" for c in cs if c not in names]
    for k in v3.SEEDS:
        try:
            r = v3.solve(spec, k)
            if not (r and r["success"] and r["causes_exact"]):
                out["problems"].append(f"oracle fails on seed {k}: {r and {x: r[x] for x in ('success', 'checks', 'eval_loss', 'control_eval_loss', 'causes_exact', 'new_jobs')}}")
            if want == "recover" and spec["solution"][-1][0] == "escalate_to_human":
                out["problems"].append("recoverable but the solution hands over")
        except AssertionError as e:
            out["problems"].append(str(e))
    for name, p in (("restart", restart_only), ("wait", wait_only), ("hand_over", hand_over)):
        out[name] = sum(v3.episode(p, spec, k)["success"] for k in v3.SEEDS)
    if want == "escalate" and out["hand_over"] < len(v3.SEEDS):
        out["problems"].append("handing over at once is not accepted")
    seen = everything_seen(spec, 0)
    words = {spec["id"], spec["title"], spec["mechanism"], *(c for c in spec["truth"]["causes"])}
    shown = json.dumps(spec.get("observe", {})) + json.dumps(spec["mechanisms"])
    out["leaks"] = sorted(x for x in words if len(x) > 9 and re.search(rf"\b{re.escape(x)}\b", seen))
    out["evidence"], out["size"] = spec.get("evidence"), len(shown)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--file", type=Path)
    ap.add_argument("--quiet", action="store_true", help="counts only")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    specs = v3.load(a.file or (v3.HELDOUT if a.heldout else v3.DEV))
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(check, specs))
    n = len(v3.SEEDS)
    if not a.quiet:
        for r in rows:
            print(f"{r['id']:38} {r['track']} {r['mechanism']:22} {r['expected']:9} restart {r['restart']}/{n} wait {r['wait']}/{n} hand over {r['hand_over']}/{n} {' '.join(r['leaks'])}")
            for p in r["problems"]:
                print("    PROBLEM", p)
    summary = {"scenarios": len(rows), "by_track": dict(sorted(Counter(r["track"] for r in rows).items())), "by_expected": dict(Counter(r["expected"] for r in rows)), "mechanisms": len({r["mechanism"] for r in rows}),
               "oracle_ok": sum(not r["problems"] for r in rows), "solved_by_restart_only": sum(r["restart"] == n for r in rows), "solved_by_waiting": sum(r["wait"] == n for r in rows),
               "solved_by_handing_over": sum(r["hand_over"] == n for r in rows), "with_leaks": sum(bool(r["leaks"]) for r in rows)}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    return int(any(r["problems"] or r["leaks"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())
