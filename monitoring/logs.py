"""CloudWatch Logs collection and parsing of the training script's JSON events."""
from __future__ import annotations

import json

from monitoring.aws import AwsCallError, call

GROUP = "/aws/sagemaker/TrainingJobs"


def fetch(logs, job: str, *, max_lines: int = 50_000) -> list[dict]:
    """All log lines of a job, ordered by time. Empty if the container never started."""
    lines: list[dict] = []
    try:
        streams = [s["logStreamName"] for s in _streams(logs, job)]
    except AwsCallError as e:
        if e.code == "ResourceNotFoundException":  # the group is created by the first job that logs
            return []
        raise
    for stream in streams:
        token = None
        while len(lines) < max_lines:
            r = call(logs, "get_log_events", logGroupName=GROUP, logStreamName=stream, startFromHead=True, **({"nextToken": token} if token else {}))
            lines += [{"stream": stream, "timestamp": e["timestamp"], "message": e["message"]} for e in r["events"]]
            if r["nextForwardToken"] == token:  # the API repeats the token at the end of a stream
                break
            token = r["nextForwardToken"]
    return sorted(lines, key=lambda x: x["timestamp"])[:max_lines]


def _streams(logs, job: str):
    kwargs = {"logGroupName": GROUP, "logStreamNamePrefix": f"{job}/"}
    while True:
        r = call(logs, "describe_log_streams", **kwargs)
        yield from r.get("logStreams", [])
        if not r.get("nextToken"):
            return
        kwargs["nextToken"] = r["nextToken"]


def events(lines: list[dict]) -> list[dict]:
    """JSON objects with an "event" key, as printed by training/train.py."""
    out = []
    for line in lines:
        text = line["message"].strip()
        if text.startswith('{"event"'):
            try:
                out.append(json.loads(text))
            except ValueError:
                continue
    return out
