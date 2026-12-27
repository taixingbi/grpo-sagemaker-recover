"""Run both frozen rule sets on the real evidence of the first job of each finished pilot case: first diagnosis and first correction only.

    python scripts/phase2b_replay.py   reads private records, writes analysis/phase2b_replay.json (no names or paths)

The revised rules were written after P1 and P2 were known, so only the blind rules give an independent result here.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery_env import rules_blind, rules_revised  # noqa: E402
from recovery_env.env import RecoveryEnv  # noqa: E402
from recovery_env.scenarios import DEV, load  # noqa: E402

TRUTH = {"P1": "host_out_of_memory", "P2": "host_memory_leak", "P3": "training_hang", "P4": "data_loading_slow"}
ACTIONS = ("update_training_configuration", "reduce_batch_size", "select_valid_checkpoint", "restore_checkpoint", "correct_data_configuration")


def value(v: str):
    for kind in (int, float):
        try:
            return kind(v)
        except ValueError:
            pass
    return v


def replay(rules, record: dict) -> dict:
    e = record["evidence"]
    m, ev = e["metadata"], e["events"]
    cfg = {"gradient_accumulation_steps": 1, "dataloader_workers": 0, "max_grad_norm": 1.0, "stop_on_nonfinite": 1, "max_runtime_seconds": m["max_runtime_seconds"], **{k: value(v) for k, v in m["hyperparameters"].items()}}
    points = [x for x in ev if x["event"] == "metric" and "train_loss" in x]
    pace = sorted((b["time"] - a["time"]) / (b["step"] - a["step"]) for a, b in zip(points, points[1:]))
    end, start = datetime.fromisoformat(m["ended"]).timestamp(), datetime.fromisoformat(m["created"]).timestamp()
    lines = [{"t": round(x["timestamp"] / 1000 - start, 1), "message": x["message"]} for x in e["logs"]]
    series = {k: [[round(datetime.fromisoformat(t).timestamp() - start, 1), v] for t, v in s] for k, s in e["instance_metrics"].items()}
    changes = []

    def call(tool, **a):
        answers = {
            "get_cloudwatch_logs": lambda: {"lines": [x for x in lines if a.get("contains", "") in x["message"]][-a.get("limit", 50):]},
            "get_training_progress": lambda: {"status": m["status"], "last_step": max((x["step"] for x in ev if "step" in x), default=0), "max_steps": cfg["max_steps"], "seconds_per_step_recent": pace[len(pace) // 2] if pace else None,
                                              "seconds_since_last_log": end - start - lines[-1]["t"], "resumed_from": None},
            "get_resource_utilization": lambda: series, "get_training_configuration": lambda: cfg,
            "get_training_metrics": lambda: {"points": [{k: v for k, v in x.items() if k not in ("event", "time")} for x in ev if x["event"] == "metric"][-a.get("last", 40):]},
            "list_checkpoints": lambda: {"checkpoints": [{"step": c["step"], "present": True, "older_versions": 0} for c in e["checkpoints"]]}}
        if tool in ACTIONS:
            changes.append([tool, a])
        return {"ok": True, "result": answers.get(tool, dict)()}

    i = rules.Incident(RecoveryEnv.plain(RecoveryEnv(load(DEV)[0], 0).reset()), call)
    i.job = {"job_name": "x", "status": m["status"], "secondary_status": m["secondary_status"], "failure_reason": (e["failure"] or {}).get("failure_reason") or "", "model_artifact": None}
    symptom = i.ending(cfg)
    getattr(i, "fix_" + symptom)()
    return {"symptom": symptom, "causes": i.causes, "right": i.causes == [TRUTH[record["case"]]], "changes": changes}


def main() -> None:
    out = {}
    for f in sorted((ROOT / "experiments/phase2b/runs").glob("P*-1.json")):
        r = json.loads(f.read_text())
        out[r["case"]] = {"truth": TRUTH[r["case"]], "blind": replay(rules_blind, r), "revised": replay(rules_revised, r)}
        for n in ("blind", "revised"):
            print(r["case"], f"{n:8}", out[r["case"]][n])
    (ROOT / "analysis/phase2b_replay.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
