"""Score the baselines, audit difficulty and leakage, and export the dataset. CPU only, a few seconds.

    python scripts/phase2b_benchmark.py            public scenarios -> datasets/phase2b, analysis/phase2b_baselines.json
    python scripts/phase2b_benchmark.py --heldout  private scenarios -> private/phase2b; only totals reach analysis/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery_env import evaluate  # noqa: E402
from recovery_env.env import RecoveryEnv  # noqa: E402
from recovery_env.scenarios import DEV, HELDOUT, SEEDS, load  # noqa: E402

LEAK = re.compile(r"\bF(0[1-9]|1[0-5])\b|inject|scenario|simulat|benchmark|ground.?truth|\bmech|held.?out", re.I)
EVIDENCE = {"describe_training_job": "status", "get_cloudwatch_logs": "logs", "get_training_metrics": "loss", "get_training_configuration": "settings", "list_checkpoints": "checkpoints", "verify_checkpoint": "checkpoints",
            "inspect_dataset": "data", "get_training_progress": "progress", "get_resource_utilization": "instance metrics"}


def signature(obs: dict) -> str:
    """What the first look shows: the status and the kind of error."""
    j = obs["job"]
    if not j:
        return "request rejected: " + obs["last_submission_error"].split(":")[0]
    if j["status"] == "InProgress":
        return "running"
    kind = re.search(r'"error_type": "(\w+)"', j["failure_reason"])
    return kind[1] if kind else "exit 137" if "137" in j["failure_reason"] else j["secondary_status"]


def difficulty(specs: list[dict]) -> dict:
    """What the informed policy had to do, and how many causes share each first symptom."""
    causes, need = defaultdict(set), {}
    for s in specs:
        obs = RecoveryEnv(s, 0).reset()
        causes[signature(obs)].add(" + ".join(s["truth"]["causes"]) or "healthy")
        e = evaluate.episode(evaluate.get("informed"), s, 0)
        tools = [t["tool"] for t in e["trace"][1:]]
        need[s["id"]] = {"evidence": len({EVIDENCE[t] for t in tools if t in EVIDENCE}), "new_jobs": e["new_jobs"], "changes": sum(t in ("update_training_configuration", "reduce_batch_size", "select_valid_checkpoint", "restore_checkpoint", "correct_data_configuration") for t in tools)}
    return {"causes_per_first_symptom": {k: sorted(v) for k, v in sorted(causes.items())}, "by_scenario": need}


def export(specs: list[dict], names: list[str], out: Path, salt: str) -> dict:
    ids = {(s["id"], k): hashlib.sha256(f"{salt}:{s['id']}:{k}".encode()).hexdigest()[:10] for s in specs for k in SEEDS}
    observations, labels, outcomes, runs, leaks = [], [], [], [], []
    for s in specs:
        for k in SEEDS:
            i = ids[s["id"], k]
            env = RecoveryEnv(s, k)
            observations.append({"episode": i, "observation": env.plain(env.reset())})
            labels.append({"episode": i, "scenario": s["id"], "family": s["family"], "seed": k, "failures": s["failures"], **s["truth"], "mechanisms": s["mechanisms"]})
            for n in names:
                r = evaluate.episode(evaluate.get(n), s, k)
                trace = r.pop("trace")
                runs.append({"episode": i, "policy": n, "steps": trace[1:]})
                outcomes.append({"episode": i, "policy": n, **{a: b for a, b in r.items() if a not in ("scenario", "family", "seed")}})
                seen = json.dumps([trace[0], *(t["response"] for t in trace[1:])])
                leaks += LEAK.findall(seen)
    for name, rows in (("observations.jsonl", observations), ("labels/labels.jsonl", labels), ("trajectories/trajectories.jsonl", runs), ("outcomes/outcomes.jsonl", outcomes)):
        f = out / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in sorted(rows, key=lambda r: (r["episode"], r.get("policy", "")))))
    return {"episodes": len(observations), "trajectories": len(runs), "leaked_terms": sorted({str(x) for x in leaks})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heldout", action="store_true")
    a = ap.parse_args()
    path = HELDOUT if a.heldout else DEV
    specs = load(path)
    names = ["escalate", "restart", "text", "blind", "informed"]
    names = [n for n in names if (ROOT / (evaluate.POLICIES[n].partition(":")[0].replace(".", "/") + ".py")).exists()]
    scores = {n: evaluate.metrics(evaluate.run(evaluate.get(n), path)) for n in names}
    raw = json.loads(path.read_text())
    data = export(specs, [n for n in names if n not in ("escalate", "restart")], ROOT / ("private/phase2b/dataset" if a.heldout else "datasets/phase2b"), raw.get("salt", "public"))
    audit = difficulty(specs)
    full = {"scores": scores, "dataset": data, "difficulty": audit}
    if a.heldout:
        (HELDOUT.parent / "results.json").write_text(json.dumps(full, indent=1) + "\n")
        for s in scores.values():
            del s["success_by_scenario"]
        need = audit["by_scenario"].values()
        full = {"scores": scores, "dataset": data, "difficulty": {"scenarios_needing_several_new_jobs": sum(n["new_jobs"] > 1 for n in need), "families": Counter(s["family"] for s in specs)}}
    target = ROOT / f"analysis/phase2b_{'heldout_totals' if a.heldout else 'baselines'}.json"
    target.write_text(json.dumps(full, indent=1) + "\n")
    for n, s in scores.items():
        print(f"{n:9} success {s['success']:.3f}  scenarios {s['scenarios_solved_on_every_seed']}/{s['scenarios']} {s['scenarios_solved_interval_95']}  causes {s['diagnosis']['root_causes_exact']:.3f}  false claims {s['recovery']['false_success_claims']}  usd {s['efficiency']['usd']}")
    print(json.dumps(data), json.dumps(audit["causes_per_first_symptom"]) if not a.heldout else "")


if __name__ == "__main__":
    main()
