"""Run the LLM agent on Phase 2C scenarios through the logged-in Claude Code CLI. No API key and no paid overage.

    python scripts/phase2c_agent.py --dev  [--ids A,B] [--seeds 0]      development pilot -> analysis/phase2c_agent_dev.json
    python scripts/phase2c_agent.py --heldout [--seeds 0,1]             private holdout   -> private/phase2c/agent.json

Set AGENT_CLAUDE to the CLI program if `claude` on the PATH is an old one. Finished incidents are kept and skipped on the next run.
A failure of the program or the network is stored apart, never replaces a result, and is run again. The run stops when the plan's usage
limit is near, or if the CLI reports paid overage. About 30 s and $0.2 (list price, covered by the plan) per incident.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery_env import agent, v3  # noqa: E402

NEAR_LIMIT = 0.85


def near_limit(row: dict) -> bool:
    a = row["agent"]
    return a["overage"] or any(w.get("utilization", 0) > NEAR_LIMIT for x in a["limits"] for w in x.get("unifiedWindows", {}).values()) or any(x.get("status") == "rejected" for x in a["limits"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--dev", action="store_true")
    which.add_argument("--heldout", action="store_true")
    ap.add_argument("--ids", default="")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--model", default="claude-opus-5-6")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    file = v3.DEV if a.dev else v3.HELDOUT
    out = a.out or (ROOT / "analysis/phase2c_agent_dev.json" if a.dev else ROOT / "private/phase2c/agent.json")
    store = json.loads(out.read_text()) if out.exists() else {"runs": [], "infrastructure_failures": []}
    done = {(r["scenario"], r["seed"], r["agent"]["model"], r["agent"]["effort"]) for r in store["runs"]}
    specs = [s for s in v3.load(file) if not a.ids or s["id"] in a.ids.split(",")]
    todo = [(s, int(k)) for k in a.seeds.split(",") for s in specs if (s["id"], int(k), a.model, a.effort) not in done]
    version = subprocess.run([os.environ.get("AGENT_CLAUDE", "claude"), "--version"], capture_output=True, text=True).stdout.strip()
    lock, stop, began = threading.Lock(), threading.Event(), time.time()

    def one(job):
        spec, seed = job
        for _ in range(2):                       # one more try after a failure of the program itself
            if stop.is_set():
                return
            row = agent.run(spec, seed, file, a.model, a.effort)
            tight = near_limit(row)
            del row["agent"]["limits"]           # usage of the owner's plan is private
            row["agent"] |= {"program": version, "date": time.strftime("%Y-%m-%d %H:%M:%S")}
            with lock:
                store["infrastructure_failures" if row["infrastructure_error"] else "runs"].append(row)
                out.write_text(json.dumps(store, indent=None) + "\n")
                name = spec["id"] if a.dev else "incident"  # private ids and outcomes stay out of the terminal
                shown = "" if a.heldout else f"success {row.get('success')} {row.get('claimed')} {row.get('causes_claimed')}"
                print(f"{len(store['runs']):3} {name:30} seed {seed} {row['agent']['wall_seconds']} s {shown} {row['infrastructure_error'] or ''}", flush=True)
            if tight:
                stop.set()
                print("stopped: the usage limit of the plan is near", flush=True)
            if not row["infrastructure_error"]:
                return
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, todo))
    runs = store["runs"]
    print(json.dumps({"runs": len(runs), "wanted": len(specs) * len(a.seeds.split(",")), "infrastructure_failures": len(store["infrastructure_failures"]), "minutes": round((time.time() - began) / 60, 1),
                      "list_price_usd": round(sum(r["agent"]["list_price_usd"] or 0 for r in runs), 2), "success": "hidden until all methods are scored" if a.heldout else sum(r["success"] for r in runs)}))
    return int(stop.is_set())


if __name__ == "__main__":
    sys.exit(main())
