"""Compare simulator v2 with the four finished pilot cases. Reads private records, writes analysis/phase2b_v2_validation.json.

The v2 evidence was taken from these cases, so agreement shows a faithful copy, not a prediction. P5 to P9 are listed as not verified.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.logs import events  # noqa: E402
from recovery_env import scenarios, v2  # noqa: E402

BASE = {"family": "validation", "title": "", "truth": {"causes": [], "resolution": "recover"}}
CASES = {  # the settings and sizes used on SageMaker, then the known fix
    "P1": ({"config": {"max_steps": 200, "dataloader_workers": 4}, "mechanisms": {"worker_memory": {"gb_per_worker": 2.9, "ramp_steps": 1}}}, {"dataloader_workers": 1}),
    "P2": ({"config": {"max_steps": 380}, "mechanisms": {"host_leak": {"gb_per_step": 0.045}}}, {}),
    "P3": ({"config": {"max_steps": 200, "max_runtime_seconds": 180}, "mechanisms": {"hang": {"attempts": [1], "step": 60}}}, {"max_runtime_seconds": 1800}),
    "P4": ({"config": {"max_steps": 200, "max_runtime_seconds": 180}, "mechanisms": {"slow_loading": {"seconds_per_batch": 1.8}}}, {"max_runtime_seconds": 1800, "dataloader_workers": 4}),
}
UNVERIFIED = {"P5": "non-finite loss in fp16", "P6": "null prompt on SageMaker", "P7": "800-step control for P8", "P8": "loss change with shuffled answers", "P9": "batch 14 fits and scales"}


def pace(ev: list[dict]) -> float | None:
    p = [x for x in ev if x["event"] == "metric" and "train_loss" in x]
    d = [(b["time"] - a["time"]) / (b["step"] - a["step"]) for a, b in zip(p, p[1:])]
    return round(statistics.median(d), 2) if d else None


def view(status: str, secondary: str, reason: str, lines: list[str], ev: list[dict], usage: dict, billed: int, silent: float) -> dict:
    top = lambda k: round(max((v for _, v in usage[k]), default=0))  # noqa: E731
    return {"status": f"{status}/{secondary}", "failure_reason": reason, "billed_seconds": billed, "last_step": max((x["step"] for x in ev if "step" in x), default=0), "seconds_per_step": pace(ev),
            "seconds_silent_before_end": round(silent), "log_lines": len(lines), "traceback_in_log": any("Traceback" in x for x in lines), "last_log_error": next((re.sub(r"pid \d+", "pid N", x).strip()[:90] for x in reversed(lines) if re.match(r"[\w.]*Error:", x)), None),
            "host_memory_max": top("MemoryUtilization"), "gpu_max": top("GPUUtilization"), "metric_points": len(usage["GPUUtilization"]), "resumed_from": next((x["checkpoint"] for x in ev if x["event"] == "resume"), None)}


def measured(case: str, n: int) -> dict:
    e = json.loads((ROOT / f"experiments/phase2b/runs/{case}-{n}.json").read_text())["evidence"]
    m = e["metadata"]
    return view(m["status"], m["secondary_status"], (e["failure"] or {}).get("failure_reason") or "", [x["message"] for x in e["logs"]], e["events"], e["instance_metrics"], m["billable_seconds"],
                datetime.fromisoformat(m["ended"]).timestamp() - e["logs"][-1]["timestamp"] / 1000)


def simulated(case: str, seed: int) -> list[dict]:
    spec, fix = CASES[case]
    env, out = v2.Env(scenarios.expand({"id": f"validate-{case}", **BASE, **spec}), seed), []
    env.reset()
    for n in (1, 2):
        j = env.world.job
        lines = [m for _, m in env.visible(j)]
        out.append(view(j.status, j.secondary, j.reason, lines, events([{"message": m} for m in lines]), env.get_resource_utilization(None), round(j.billed(env.world.now)), j.end - env.visible(j)[-1][0]))
        if n == 1:
            if fix:
                assert env.step("update_training_configuration", {"changes": fix})["ok"]
            assert env.step("restart_training_job")["ok"]
            env.step("continue_monitoring", {"minutes": 60})
    return out


SAME = ("status", "failure_reason", "traceback_in_log", "last_log_error", "resumed_from")


def main() -> None:
    result = {}
    for case in CASES:
        sims = [simulated(case, k) for k in range(5)]
        for n in (1, 2):
            real, sim = measured(case, n), [s[n - 1] for s in sims]
            numbers = {k: {"measured": real[k], "simulated": [min(s[k] for s in sim), max(s[k] for s in sim)] if all(s[k] is not None for s in sim) else None} for k in real if k not in SAME}
            result[f"{case}-{n}"] = {"same": {k: all(s[k] == real[k] for s in sim) for k in SAME}, "differs": {k: {"measured": real[k], "simulated": sorted({str(s[k]) for s in sim})} for k in SAME if any(s[k] != real[k] for s in sim)}, "numbers": numbers}
            print(case, n, result[f"{case}-{n}"]["same"], result[f"{case}-{n}"]["differs"])
            print("    ", {k: (v["measured"], v["simulated"]) for k, v in numbers.items()})
    (ROOT / "analysis/phase2b_v2_validation.json").write_text(json.dumps({"compared": result, "not_verified": UNVERIFIED}, indent=1) + "\n")


if __name__ == "__main__":
    main()
