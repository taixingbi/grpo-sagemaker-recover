"""Training job status, metadata and failure evidence. Read-only."""
from __future__ import annotations

import json
import re
import time
from typing import Callable

from monitoring.aws import AwsCallError, call, redact

TERMINAL = {"Completed", "Failed", "Stopped"}
_PREFIX = re.compile(r"^\s*(\w*(?:Error|Exception))\b")
_EXIT = re.compile(r"exit code:?\s*(-?\d+)", re.I)


def describe(sm, name: str) -> dict:
    return call(sm, "describe_training_job", TrainingJobName=name)


def wait(sm, name: str, *, timeout: float, poll: float = 30, on_change: Callable[[dict], None] | None = None,
         sleep=time.sleep, clock=time.monotonic, max_transient: int = 5) -> dict:
    """Poll until the job ends. Raises TimeoutError at `timeout`; the job itself keeps running."""
    deadline, last, failures = clock() + timeout, None, 0
    while True:
        try:
            d, failures = describe(sm, name), 0
        except AwsCallError as e:
            failures += 1
            if not e.transient or failures > max_transient:
                raise
        else:
            now = (d["TrainingJobStatus"], d.get("SecondaryStatus"))
            if now != last and on_change:
                on_change(d)
            last = now
            if d["TrainingJobStatus"] in TERMINAL:
                return d
        if clock() + poll > deadline:
            raise TimeoutError(f"{name} still {last} after {timeout:.0f}s of polling")
        sleep(poll)


def metadata(d: dict) -> dict:
    """The stable, shareable subset of DescribeTrainingJob."""
    ts = lambda k: d[k].isoformat() if d.get(k) else None  # noqa: E731
    rc = d.get("ResourceConfig", {})
    return {
        "job": d["TrainingJobName"], "status": d["TrainingJobStatus"], "secondary_status": d.get("SecondaryStatus"),
        "image": redact(d.get("AlgorithmSpecification", {}).get("TrainingImage", "")),
        "instance_type": rc.get("InstanceType"), "instance_count": rc.get("InstanceCount"),
        "hyperparameters": d.get("HyperParameters", {}),
        "created": ts("CreationTime"), "started": ts("TrainingStartTime"), "ended": ts("TrainingEndTime"),
        "training_seconds": d.get("TrainingTimeInSeconds"), "billable_seconds": d.get("BillableTimeInSeconds"),
        "max_runtime_seconds": d.get("StoppingCondition", {}).get("MaxRuntimeInSeconds"),
        "transitions": [{"status": t["Status"], "message": redact(t.get("StatusMessage", "")), "start": t["StartTime"].isoformat(),
                         "end": t["EndTime"].isoformat() if t.get("EndTime") else None} for t in d.get("SecondaryStatusTransitions", [])],
        "final_metrics": {m["MetricName"]: m["Value"] for m in d.get("FinalMetricDataList", [])},
    }


def failure_evidence(d: dict) -> dict | None:
    """What SageMaker reported about a job that did not complete. States no root cause."""
    status, secondary = d["TrainingJobStatus"], d.get("SecondaryStatus")
    if status not in {"Failed", "Stopped"}:
        return None
    reason = d.get("FailureReason", "")
    prefix, code = _PREFIX.search(reason), _EXIT.search(reason)
    container = None
    start = reason.find('{"error_type"')  # record written by training/train.py
    if start >= 0:
        try:
            container = json.JSONDecoder().raw_decode(reason[start:])[0]
        except ValueError:
            pass  # truncated by the service; the raw text is kept below
    return {"status": status, "secondary_status": secondary, "failure_reason": redact(reason), "reported_class": prefix[1] if prefix else None,
            "exit_code": int(code[1]) if code else None, "container_record": container,
            "ended_during": next((t["Status"] for t in reversed(d.get("SecondaryStatusTransitions", []))
                                  if t["Status"] not in {"Failed", "Stopped", "Stopping", "Completed"}), None)}
