"""Compare the cloud pilot with configs/phase2b_pilot_criteria.json, which was fixed before launch. Reads private records; writes no names or paths.

    python scripts/phase2b_pilot_compare.py   -> analysis/phase2b_pilot.json
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/phase2b/runs"
CRITERIA = json.loads((ROOT / "configs/phase2b_pilot_criteria.json").read_text())["expected"]


def seconds(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


def summary(case: str, n: int) -> dict | None:
    f = RUNS / f"{case}-{n}.json"
    if not f.exists():
        return None
    e = json.loads(f.read_text())["evidence"]
    meta, fail, ev = e["metadata"], e["failure"] or {}, e["events"]
    loss = {x["step"]: x["train_loss"] for x in ev if x["event"] == "metric" and "train_loss" in x}
    times = [(x["step"], x["time"]) for x in ev if x["event"] == "metric" and "train_loss" in x]
    pace = [(t1 - t0) / (s1 - s0) for (s0, t0), (s1, t1) in zip(times, times[1:]) if s1 > s0]
    begin = next((x["time"] for x in ev if x["event"] == "data"), None)
    series = lambda k: [round(v, 1) for t, v in e["instance_metrics"][k] if begin and seconds(t) >= begin - 60]  # noqa: E731
    last_log = max((x["timestamp"] / 1000 for x in e["logs"]), default=None)
    return {"status": meta["status"], "secondary_status": meta["secondary_status"], "exit_code": fail.get("exit_code"), "failure": fail.get("container_record"), "failure_reason": (fail.get("failure_reason") or "")[:400],
            "billed_seconds": meta["billable_seconds"], "last_step": max([x["step"] for x in ev if "step" in x], default=0), "seconds_per_step": round(median(pace), 3) if pace else None,
            "eval_loss": next((x["eval_loss"] for x in ev if x["event"] == "completed"), None), "train_loss": loss, "resumed_from": next((x["checkpoint"] for x in ev if x["event"] == "resume"), None),
            "seconds_silent_before_end": round(seconds(meta["ended"]) - last_log) if last_log else None,
            "gpu": series("GPUUtilization"), "gpu_memory": series("GPUMemoryUtilization"), "host_memory": series("MemoryUtilization"),
            "error_lines": [x["message"][:300] for x in e["logs"] if any(w in x["message"] for w in ("Error", "Killed", "killed by signal")) and '"event"' not in x["message"]][-6:]}


def checks(r: dict) -> dict[str, list[bool]]:
    """One truth value per statement in the criteria file, in the same order."""
    out = {}
    done = lambda x: bool(x) and x["status"] == "Completed"  # noqa: E731
    bare137 = lambda x: x["status"] == "Failed" and x["exit_code"] == 137 and not x["failure"]  # noqa: E731
    timeout = lambda x: x["secondary_status"] == "MaxRuntimeExceeded"  # noqa: E731
    for case, (a, b) in r.items():
        if not a:
            continue
        f = a["failure"] or {}
        late = lambda x: [v for k, v in x["train_loss"].items() if k >= 200 and isinstance(v, (int, float))]  # noqa: E731
        control = r["P7"][0]
        out[case] = {
            "P1": lambda: [bare137(a), done(b)],
            "P2": lambda: [bare137(a), len(a["host_memory"]) > 1 and a["host_memory"][-1] - a["host_memory"][0] > 15, done(b)],
            "P3": lambda: [timeout(a), (a["seconds_silent_before_end"] or 0) > 200, bool(a["gpu"]) and min(a["gpu"]) < 10, done(b)],
            "P4": lambda: [timeout(a), bool(a["gpu"][1:-1]) and max(a["gpu"][1:-1]) < 71, done(b) and b["seconds_per_step"] <= a["seconds_per_step"] / 2],
            "P5": lambda: [f.get("error_type") == "FloatingPointError" and "non-finite train_loss" in f.get("message", ""), done(b)],
            "P6": lambda: [f.get("error_type") == "ValueError" and "You need to specify either `text` or `text_target`" in f.get("message", "")],
            "P7": lambda: [done(a), done(a) and abs(a["eval_loss"] - 2.148) <= 0.02],
            "P8": lambda: [done(a), done(a) and done(control) and a["eval_loss"] > control["eval_loss"] + 0.02, done(a) and done(control) and median(late(a)) > median(late(control)) + 0.3],
            "P9": lambda: [done(a), bool(a["seconds_per_step"]) and abs(a["seconds_per_step"] / 0.665 - 1) <= 0.2],
        }[case]()
    return out


def main() -> None:
    runs = {c: (summary(c, 1), summary(c, 2)) for c in CRITERIA}
    verdicts = checks(runs)
    result = {"cases_run": len(verdicts), "cases_matching": sum(all(v) for v in verdicts.values()),
              "cases": {c: {"matches": all(verdicts[c]), "statements": dict(zip(CRITERIA[c], verdicts[c])), "attempts": [x for x in runs[c] if x]} for c in verdicts}}
    (ROOT / "analysis/phase2b_pilot.json").write_text(json.dumps(result, indent=1) + "\n")
    for c, v in result["cases"].items():
        print(c, "MATCH " if v["matches"] else "DIFFERS", v["statements"])
        for x in v["attempts"]:
            print("   ", {k: y for k, y in x.items() if k not in ("train_loss",) and y not in (None, [], "")})
    print(result["cases_matching"], "of", result["cases_run"])


if __name__ == "__main__":
    main()
