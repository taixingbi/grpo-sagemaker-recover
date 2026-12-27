"""Phase 2B cloud pilot.   plan | run --approve-usd N (PAID) [--only P1] | spend"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from injection import pilot2b  # noqa: E402
from injection.budget import BudgetExceeded, Ledger  # noqa: E402
from training import job  # noqa: E402

PRIVATE = ROOT / "experiments" / "phase2b"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["plan", "run", "spend"])
    ap.add_argument("--only")
    ap.add_argument("--approve-usd", type=float)
    a = ap.parse_args()
    cfg, p = job.load_config(), pilot2b.load()
    ledger = Ledger(PRIVATE / "ledger.jsonl", p["budget_usd"] - p["non_compute_allowance_usd"])
    if a.cmd == "plan":
        print(json.dumps(pilot2b.plan(cfg, p), indent=2))
    elif a.cmd == "spend":
        print(json.dumps({"jobs": len(ledger.jobs), "settled_usd": round(ledger.settled, 4), "committed_usd": round(ledger.committed, 4)}))
    else:
        if a.approve_usd is None or a.approve_usd < p["budget_usd"]:
            sys.exit(f"refused: needs --approve-usd {p['budget_usd']:g}, a Phase 2B budget approved by the project owner")
        from injection.platform import Platform
        from sm import BUILD, content_id
        PRIVATE.mkdir(parents=True, exist_ok=True)
        lock = open(PRIVATE / "lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        platform = Platform(cfg, os.environ["BUCKET"], os.environ["ROLE_ARN"])
        try:
            pilot2b.Pilot(platform, cfg, p, PRIVATE, ledger, f"inputs/{content_id(BUILD)}", BUILD / "train").run(a.only)
        except BudgetExceeded as e:
            print(f"stopped: {e}")
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
