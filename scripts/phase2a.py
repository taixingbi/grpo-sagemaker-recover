"""Phase 2A controller.   plan | run --stage pilot|rest --approve-usd N (PAID) | spend | export"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from injection import records, scenarios as sc  # noqa: E402
from injection.budget import BudgetExceeded, Ledger  # noqa: E402
from injection.runner import Runner  # noqa: E402
from training import job  # noqa: E402

PRIVATE = ROOT / "experiments" / "phase2a"  # git-ignored: raw logs and the ledger
PUBLIC = ROOT / "datasets" / "phase2a"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["plan", "run", "spend", "export"])
    ap.add_argument("--stage", choices=["pilot", "rest"])
    ap.add_argument("--only", help="run just this scenario of the stage")
    ap.add_argument("--hold", help="leave this scenario's unfinished episodes for later")
    ap.add_argument("--first", type=int, help="run only this many unfinished episodes")
    ap.add_argument("--approve-usd", type=float)
    a = ap.parse_args()
    cfg, p = job.load_config(), sc.load()
    order, n = sc.schedule(p), len(p["scenarios"])
    ledger = Ledger(PRIVATE / "ledger.jsonl", p["budget_usd"] - p["non_compute_allowance_usd"])
    if a.cmd == "plan":
        worst = 2 * job.max_compute_cost(cfg)
        print(json.dumps({"episodes": len(order), "budget_usd": p["budget_usd"], "compute_limit_usd": ledger.limit,
                          "max_jobs": 2 * len(order) - p["repetitions"], "max_usd_per_episode": round(worst, 3)}, indent=2))
    elif a.cmd == "spend":
        print(json.dumps({"jobs": len(ledger.jobs), "settled_usd": round(ledger.settled, 4), "committed_usd": round(ledger.committed, 4), "limit_usd": ledger.limit}))
    elif a.cmd == "run":
        if not a.stage or a.approve_usd is None or a.approve_usd < p["budget_usd"]:
            sys.exit(f"refused: needs --stage and --approve-usd {p['budget_usd']:g}, the approved Phase 2A budget")
        from injection.platform import Platform
        from sm import BUILD, content_id
        PRIVATE.mkdir(parents=True, exist_ok=True)
        lock = open(PRIVATE / "lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one controller at a time
        todo = [e for e in (order[:n] if a.stage == "pilot" else order[n:]) if a.only in (None, e["scenario"]) and e["scenario"] != a.hold]
        r = Runner(Platform(cfg, os.environ["BUCKET"], os.environ["ROLE_ARN"]), cfg, p, PRIVATE, ledger, f"inputs/{content_id(BUILD)}")
        if a.first:
            todo = [e for e in todo if not r.load(e)["done"]][:a.first]
        try:
            r.run_all(todo, order)
        except BudgetExceeded as e:
            print(f"stopped: {e}")
            return 3
    else:
        files = [PRIVATE / "episodes" / f"{e['id']}.json" for e in order]
        states = [s for s in (json.loads(f.read_text()) for f in files if f.exists()) if s["attempts"]]
        if waiting := [s["episode"]["id"] for s in states if any("to_verify" in a for a in s["attempts"].values())]:
            sys.exit(f"models not checked yet: {waiting}")
        ref = records.reference(states)
        states.sort(key=lambda s: s["episode"]["id"])  # run order would hint at the label
        obs = [records.observation(s) for s in states]
        if bad := {o["episode"]: w for o in obs if (w := sc.leaks(json.dumps(o)))}:
            sys.exit(f"observations leak experiment terms: {bad}")
        write_jsonl(PUBLIC / "observations.jsonl", obs)
        write_jsonl(PUBLIC / "labels" / "labels.jsonl", [records.label(s) for s in states])
        write_jsonl(PUBLIC / "outcomes" / "outcomes.jsonl", [records.outcome(s, ref, p["eval_loss_tolerance"]) for s in states])
        print(json.dumps({"episodes": len(states), "unfinished": sum(not s["done"] for s in states), "reference": ref}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
