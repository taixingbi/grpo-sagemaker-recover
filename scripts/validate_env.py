"""Compare the simulator with the 28 valid SageMaker episodes of Phase 2A. Writes analysis/phase2b_env_validation.json.

The simulator's constants were taken from the same episodes, so this checks consistency, not prediction.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery_env import scenarios  # noqa: E402
from recovery_env.env import RecoveryEnv  # noqa: E402

STOP = {"observe_after_seconds": 9999, "operator_stop": False}
CASES = {  # Phase 2A scenario -> simulated set-up, then the Phase 2A recovery action
    "C00": ({"config": {"max_steps": 200}}, []),
    "F01": ({"config": {"max_steps": 200, "batch_size": 32}}, [("update_training_configuration", {"changes": {"batch_size": 8}})]),
    "F02": ({"config": {"max_steps": 200}, "mechanisms": {"kill": {"attempts": [1], "step": {"range": [70, 100]}}}}, []),
    "F03": ({"config": {"max_steps": 200}, "mechanisms": {"kill": {"attempts": [1], "step": 160}}, "history": [{"then": [{"op": "corrupt", "steps": [150]}, {"op": "delete", "steps": [100]}]}, {}]}, [("restore_checkpoint", {"step": 150})]),
    "F04": ({"config": {"max_steps": 200, "train_uri": "data/v3/training"}, "datasets": {"data/v3/training": {"state": "missing"}, "data/v3/train": {"state": "ok"}}, "history": [], "api_rejects_first": True},
            [("correct_data_configuration", {"uri": "data/v3/train"})]),
    "F05": ({"config": {"max_steps": 800, "max_runtime_seconds": 180}}, [("update_training_configuration", {"changes": {"max_runtime_seconds": 1800}})]),
}


def shape(reason: str, status: str) -> str:
    kind = re.search(r'"error_type": "(\w+)"', reason)
    code = re.search(r"exit code: (\d+)", reason)
    return f"{status}/{kind[1] if kind else '-'}/{code[1] if code else '-'}"


def measured() -> dict:
    read = lambda f: [json.loads(x) for x in (ROOT / "datasets/phase2a" / f).read_text().splitlines()]  # noqa: E731
    lab, out = ({r["episode"]: r for r in read(f)} for f in ("labels/labels.jsonl", "outcomes/outcomes.jsonl"))
    rows = {}
    for o in read("observations.jsonl"):
        e = o["episode"]
        if not lab[e]["injection_valid"]["ok"]:
            continue
        r = out[e]
        first = "Rejected/ValidationException/-" if o["api_error"] else shape((o["failure"] or {}).get("failure_reason") or "", o["job"]["secondary_status"])
        rows.setdefault(lab[e]["scenario"], []).append({"first": first, "recovered": r["recovered"], "billed": list(r["billed_seconds"].values()), "resumed_from": r.get("resumed_from_step", 0),
                                                        "eval_loss": r["eval_loss"]})
    return rows


def simulated(sid: str) -> list[dict]:
    spec, actions = CASES[sid]
    rows = []
    for seed in range(5):
        e = RecoveryEnv(scenarios.expand({"id": f"validate-{sid}", "family": "validation", "title": "", "truth": {"causes": [], "resolution": "recover"}, **spec}), seed)
        obs = e.reset()
        j = obs["job"]
        first = "Rejected/ValidationException/-" if not j else shape(j["failure_reason"], j["secondary_status"])
        billed = [j["billable_seconds"]] if j else [0]
        ok, resumed = None, 0
        if sid != "C00":
            for name, args in actions:
                assert e.step(name, args)["ok"]
            assert e.step("restart_training_job")["ok"]
            j = e.step("continue_monitoring", {"minutes": 60})["result"]
            billed.append(j["billable_seconds"])
            e.step("close_incident", {"root_causes": [], "resolution": "recovered"})
            ok = e.result["run_verified"]
            resumed = int((e.get_training_progress(None)["resumed_from"] or "x-0").split("-")[1])
        rows.append({"first": first, "recovered": ok, "billed": billed, "resumed_from": resumed, "eval_loss": e.world.job.artifact["eval_loss"]})
    return rows


def main() -> None:
    real, result = measured(), {}
    for sid in CASES:
        a, b = real[sid], simulated(sid)
        med = lambda rows, i: round(statistics.median(r["billed"][i] for r in rows))  # noqa: E731
        result[sid] = {"episodes_measured": len(a), "first_result_measured": sorted({r["first"] for r in a}), "first_result_simulated": sorted({r["first"] for r in b}),
                       "recovered_measured": sorted({str(r["recovered"]) for r in a}), "recovered_simulated": sorted({str(r["recovered"]) for r in b}),
                       "billed_median_measured": [med(a, i) for i in range(len(a[0]["billed"]))], "billed_median_simulated": [med(b, i) for i in range(len(b[0]["billed"]))],
                       "resumed_from_measured": sorted({r["resumed_from"] for r in a}), "resumed_from_simulated": sorted({r["resumed_from"] for r in b}),
                       "eval_loss_measured": round(statistics.mean(r["eval_loss"] for r in a), 4), "eval_loss_simulated": round(statistics.mean(r["eval_loss"] for r in b), 4)}
        r = result[sid]
        r["agrees"] = r["first_result_measured"] == r["first_result_simulated"] and r["recovered_measured"] == r["recovered_simulated"]
        print(sid, json.dumps(r))
    (ROOT / "analysis/phase2b_env_validation.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
