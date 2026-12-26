"""Turn private episode files into the shareable dataset: observations, labels and outcomes, kept apart."""
from __future__ import annotations

import re
import statistics
from datetime import datetime

from injection import scenarios as sc
from injection.runner import status
from monitoring.aws import redact

_BUCKET = re.compile(r"s3://[^/\s\"']+/")
_INPUTS = re.compile(r"inputs/[0-9a-f]{16}/")


def clean(text: str) -> str:
    return _INPUTS.sub("inputs/<version>/", _BUCKET.sub("s3://<bucket>/", redact(text)))


def scrub(o):
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items()}
    if isinstance(o, list):
        return [scrub(v) for v in o]
    return clean(o) if isinstance(o, str) else o


def ts(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


def ended(m: dict) -> float:
    """End time; jobs that fail before training may lack TrainingEndTime."""
    return ts(m["ended"] or max(t["end"] or t["start"] for t in m["transitions"]))


def progress(events: list[dict]) -> int:
    return max((e["step"] for e in events if "step" in e and e["event"] in {"metric", "checkpoint_saved", "stopped_by_sigterm"}), default=0)


def observation(st: dict) -> dict:
    """What an agent could see right after attempt 1 ended, with times relative to submission."""
    a, eid = st["attempts"]["1"], st["episode"]["id"]
    if "rejected" in a:
        e = {k: v for k, v in a["rejected"].items() if k not in {"time", "request_id"}}
        return scrub({"episode": eid, "request": a["request"], "api_error": e, "job": None})
    ev, m = a["evidence"], a["evidence"]["metadata"]
    t0 = ts(m["created"])
    rel = lambda s: None if s is None else round(ts(s) - t0, 1)  # noqa: E731
    return scrub({
        "episode": eid, "request": a["request"], "api_error": None,
        "job": {**{k: m[k] for k in ("status", "secondary_status", "instance_type", "training_seconds", "billable_seconds", "max_runtime_seconds")},
                "transitions": [{**t, "start": rel(t["start"]), "end": rel(t["end"])} for t in m["transitions"]]},
        "failure": ev["failure"],
        "logs": [{"t": round(x["timestamp"] / 1000 - t0, 1), "message": x["message"]} for x in ev["logs"]],
        "instance_metrics": {k: [[rel(t), round(v, 1)] for t, v in s] for k, s in ev["instance_metrics"].items()},
        "checkpoints": ev["checkpoints"], "last_step_seen": progress(ev["events"]),
    })


def label(st: dict) -> dict:
    ep = st["episode"]
    return {"episode": ep["id"], "scenario": ep["scenario"], "repetition": ep["repetition"], **sc.TRUTH[ep["scenario"]],
            "injection_valid": injection_valid(st)}


def injection_valid(st: dict) -> dict:
    """Did attempt 1 show the signature this fault must have? Decided from evidence, not from intent."""
    a, s = st["attempts"]["1"], st["episode"]["scenario"]
    if "rejected" in a:
        ok = s == "F04" and "S3" in a["rejected"]["message"]
        return {"ok": ok, "basis": f"API rejection: {a['rejected']['code']}"}
    ev = a["evidence"]
    state, sec, f, record = status(a), ev["metadata"]["secondary_status"], ev["failure"] or {}, (ev["failure"] or {}).get("container_record") or {}
    last = ev["events"][-1] if ev["events"] else {}
    checks = {
        "C00": (state == "Completed", state),
        "F01": (record.get("error_type") == "OutOfMemoryError" or last.get("error_type") == "OutOfMemoryError", f"error_type={record.get('error_type') or last.get('error_type')}"),
        "F02": (state == "Failed" and f.get("exit_code") == 137 and last.get("event") != "failed", f"exit_code={f.get('exit_code')}"),
        "F03": ((record.get("error_type") or last.get("error_type")) == "CheckpointError" and any("hash mismatch" in str(e.get("problems")) for e in ev["events"]),
                f"error_type={record.get('error_type') or last.get('error_type')}"),
        "F04": (state == "Failed" and not ev["events"], f"secondary={sec}, reason={clean(f.get('failure_reason', ''))[:80]}"),
        "F05": (state in {"Stopped", "Failed"} and sec == "MaxRuntimeExceeded", f"secondary={sec}"),
    }
    ok, basis = checks[s]
    return {"ok": bool(ok), "basis": basis}


def outcome(st: dict, reference: dict, tolerance: float) -> dict:
    """Verified result and costs of the whole episode. `reference` is the mean of the controls."""
    ep, atts = st["episode"], st["attempts"]
    final = atts.get("2", atts["1"])
    billed = {n: 0 if "rejected" in a else a["evidence"]["metadata"]["billable_seconds"] or 0 for n, a in atts.items()}
    out = {"episode": ep["id"], "attempts": {n: status(a) for n, a in atts.items()}, "billed_seconds": billed, "notes": st["notes"]}
    model = final.get("model")
    steps = int(final["request"]["hyperparameters"]["max_steps"])
    comparable = steps == int(reference["max_steps"])  # the controls say nothing about a run of another length
    checks = {"completed": status(final) == "Completed", "all_steps": bool(model) and model["step"] == steps, "model_hashes": bool(model) and model["ok"],
              "eval_loss_close": bool(model) and model["eval_loss"] is not None and abs(model["eval_loss"] - reference["eval_loss"]) <= tolerance}
    if not comparable:
        checks["eval_loss_close"] = None
    out |= {"eval_loss": model and model["eval_loss"]}
    if "2" in atts:
        ev1 = [] if "rejected" in atts["1"] else atts["1"]["evidence"]["events"]
        resumed = next((int(e["checkpoint"].split("-")[1]) for e in final.get("evidence", {}).get("events", []) if e["event"] == "resume"), 0)
        available = 150 if ep["scenario"] == "F03" else max((c["step"] for c in ([] if "rejected" in atts["1"] else atts["1"]["evidence"]["checkpoints"]) if c["sizes_ok"]), default=0)
        checks["resumed_from_expected"] = resumed == (available if ep["scenario"] in sc.RESUMES else 0)
        before = max(progress(ev1), available if ep["scenario"] == "F03" else 0)
        out |= {"last_step_before_failure": before, "resumed_from_step": resumed, "steps_repeated": max(0, before - resumed)} | latency(atts, before)
    out["checks"] = checks
    out["recovered"] = all(v for v in checks.values() if v is not None) if "2" in atts else None
    out["excess_billed_seconds"] = round(sum(billed.values()) - reference["billed_seconds"], 1) if ep["scenario"] != "C00" and comparable else None
    out["compute_usd"] = round(sum(billed.values()) * 0.736 / 3600, 4)
    return out


def latency(atts: dict, before: int) -> dict:
    """Seconds from failure to regained progress, with platform start-up separated from execution."""
    a, b = atts["1"], atts["2"]
    if "rejected" in b:
        return {}
    m = b["evidence"]["metadata"]
    failed = a["rejected"]["time"] if "rejected" in a else ended(a["evidence"]["metadata"])
    created = ts(m["created"])
    training = next((ts(t["start"]) for t in m["transitions"] if t["status"] == "Training"), None)
    regained = next((e["time"] for e in b["evidence"]["events"] if e["event"] in {"metric", "checkpoint_saved"} and e["step"] > before), None)
    r = lambda x, y: None if x is None or y is None else round(x - y, 1)  # noqa: E731
    return {"latency_seconds": {"controller": r(created, failed), "platform_startup": r(training, created), "execution": r(regained, training), "total": r(regained, failed)}}


def reference(states: list[dict]) -> dict:
    c = [s["attempts"]["1"] for s in states if s["episode"]["scenario"] == "C00" and s["done"] and status(s["attempts"]["1"]) == "Completed"]
    if not c:
        raise ValueError("no completed control episode")
    return {"n": len(c), "max_steps": c[0]["request"]["hyperparameters"]["max_steps"], "eval_loss": statistics.mean(a["model"]["eval_loss"] for a in c),
            "billed_seconds": statistics.mean(a["evidence"]["metadata"]["billable_seconds"] for a in c)}
