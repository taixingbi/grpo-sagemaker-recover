"""Command line for SageMaker training runs.

Free, read-only or local:  plan, prepare, status, wait, collect, checkpoints, verify-model
Changes AWS:               upload --yes, submit --approve-usd N (PAID), stop, cleanup --yes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monitoring import artifacts, jobs, logs, metrics  # noqa: E402
from monitoring.aws import AwsCallError, call, client  # noqa: E402
from training import inputs, job  # noqa: E402
from training.checkpointing import sha256  # noqa: E402

BUILD = ROOT / "datasets" / "raw" / "channels"
EXPERIMENTS = ROOT / "experiments"


def show(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def content_id(directory: Path) -> str:
    """Hash of all channel files, so an uploaded input set never changes under the same name."""
    h = hashlib.sha256()
    for p in sorted(p for p in directory.rglob("*") if p.is_file()):
        h.update(f"{p.relative_to(directory)}:{sha256(p)}\n".encode())
    return h.hexdigest()[:16]


def upload(s3, bucket: str, directory: Path, prefix: str) -> int:
    existing = {o["Key"]: o["Size"] for o in artifacts.list_objects(s3, bucket, prefix + "/")}
    sent = 0
    for p in sorted(p for p in directory.rglob("*") if p.is_file()):
        key = f"{prefix}/{p.relative_to(directory)}"
        if existing.get(key) != p.stat().st_size:
            with open(p, "rb") as h:
                call(s3, "put_object", Bucket=bucket, Key=key, Body=h, ChecksumAlgorithm="SHA256")
            sent += 1
    return sent


def collect(cfg: dict, name: str) -> Path:
    """Save everything known about a job. Each source is independent, so one failure loses only itself."""
    region, out = cfg["region"], EXPERIMENTS / name
    out.mkdir(parents=True, exist_ok=True)
    d = jobs.describe(client("sagemaker", region), name)
    save = lambda n, o: (out / n).write_text(json.dumps(o, indent=2, default=str) + "\n")  # noqa: E731
    save("metadata.json", jobs.metadata(d))
    save("failure.json", jobs.failure_evidence(d))
    errors = []
    try:
        lines = logs.fetch(client("logs", region), name)
        (out / "logs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        save("events.json", logs.events(lines))
    except AwsCallError as e:
        errors.append(e.to_dict())
    start = d["CreationTime"]
    try:
        end = (d.get("TrainingEndTime") or datetime.now(timezone.utc)) + timedelta(minutes=2)
        save("instance_metrics.json", metrics.instance_metrics(client("cloudwatch", region), name, start, end))
    except AwsCallError as e:
        errors.append(e.to_dict())
    try:
        save("checkpoints.json", artifacts.inspect_checkpoints(client("s3", region), d["CheckpointConfig"]["S3Uri"]))
    except AwsCallError as e:
        errors.append(e.to_dict())
    save("collection_errors.json", errors)
    return out


def cleanup(s3, bucket: str, prefix: str, *, execute: bool) -> dict:
    """Delete every object version under runs/<id>/ or inputs/<id>/. Lists only, unless `execute`."""
    parts = prefix.strip("/").split("/")
    if len(parts) != 2 or parts[0] not in {"runs", "inputs"} or not parts[1]:
        raise ValueError("prefix must be runs/<id> or inputs/<id>")
    kwargs = {"Bucket": bucket, "Prefix": "/".join(parts) + "/"}
    doomed, size = [], 0
    while True:
        r = call(s3, "list_object_versions", **kwargs)
        for v in r.get("Versions", []) + r.get("DeleteMarkers", []):
            doomed.append({"Key": v["Key"], "VersionId": v["VersionId"]})
            size += v.get("Size", 0)
        if not r.get("IsTruncated"):
            break
        kwargs |= {"KeyMarker": r["NextKeyMarker"], "VersionIdMarker": r["NextVersionIdMarker"]}
    errors = []
    if execute:
        for i in range(0, len(doomed), 1000):
            errors += call(s3, "delete_objects", Bucket=bucket, Delete={"Objects": doomed[i:i + 1000], "Quiet": True}).get("Errors", [])
    return {"prefix": kwargs["Prefix"], "versions": len(doomed), "bytes": size, "deleted": execute and not errors, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=job.CONFIG)
    sub = p.add_subparsers(dest="cmd", required=True)
    add = lambda n, *a: [s := sub.add_parser(n), [s.add_argument(*x[0], **x[1]) for x in a]][0]  # noqa: E731
    run = [(("--run-id",), {"required": True}), (("--attempt",), {"type": int, "default": 1}), (("--bucket",), {"required": True}), (("--role-arn",), {"required": True})]
    name = (("job",), {})
    add("prepare")
    add("plan", *run)
    add("upload", (("--bucket",), {"required": True}), (("--yes",), {"action": "store_true"}))
    add("submit", *run, (("--approve-usd",), {"type": float}))
    add("status", name)
    add("wait", name, (("--timeout",), {"type": float, "default": 5400}))
    add("collect", name)
    add("checkpoints", (("s3_uri",), {}))
    add("verify-model", name)
    add("stop", name)
    add("cleanup", (("--bucket",), {"required": True}), (("--prefix",), {"required": True}), (("--yes",), {"action": "store_true"}))
    a = p.parse_args(argv)
    try:
        cfg = job.load_config(a.config)
        aws = lambda s: client(s, cfg["region"])  # noqa: E731
        if a.cmd == "prepare":
            inputs.prepare(cfg, BUILD)
            show({"channels": str(BUILD.relative_to(ROOT)), "inputs_prefix": f"inputs/{content_id(BUILD)}"})
        elif a.cmd in {"plan", "submit"}:
            if not BUILD.is_dir():
                raise ValueError("run 'prepare' first")
            prefix = f"inputs/{content_id(BUILD)}"
            request = job.build_request(cfg, run_id=a.run_id, attempt=a.attempt, bucket=a.bucket, role_arn=a.role_arn, inputs_prefix=prefix)
            if a.cmd == "plan":
                show({"request": request, "max_compute_usd": round(job.max_compute_cost(cfg), 3), "submitted": False})
            else:
                show({"submitted": job.submit(aws("sagemaker"), cfg, request, approved_usd=a.approve_usd)})
        elif a.cmd == "upload":
            prefix = f"inputs/{content_id(BUILD)}"
            files = [f for f in BUILD.rglob("*") if f.is_file()]
            summary = {"to": f"s3://{a.bucket}/{prefix}/", "files": len(files), "bytes": sum(f.stat().st_size for f in files)}
            show(summary | {"uploaded": upload(aws("s3"), a.bucket, BUILD, prefix) if a.yes else "dry run; add --yes"})
        elif a.cmd == "status":
            d = jobs.describe(aws("sagemaker"), a.job)
            show({"metadata": jobs.metadata(d), "failure": jobs.failure_evidence(d)})
        elif a.cmd == "wait":
            d = jobs.wait(aws("sagemaker"), a.job, timeout=a.timeout, on_change=lambda d: print(d["TrainingJobStatus"], d.get("SecondaryStatus"), flush=True))
            show(jobs.failure_evidence(d) or {"status": d["TrainingJobStatus"]})
            return 0 if d["TrainingJobStatus"] == "Completed" else 1
        elif a.cmd == "collect":
            show({"saved": str(collect(cfg, a.job).relative_to(ROOT))})
        elif a.cmd == "checkpoints":
            show(artifacts.inspect_checkpoints(aws("s3"), a.s3_uri))
        elif a.cmd == "verify-model":
            uri = jobs.describe(aws("sagemaker"), a.job).get("ModelArtifacts", {}).get("S3ModelArtifacts")
            if not uri:
                raise ValueError("the job has no model artifact")
            with tempfile.TemporaryDirectory() as tmp:
                r = artifacts.verify_model(aws("s3"), uri, Path(tmp))
            show(r)
            return 0 if r["ok"] else 1
        elif a.cmd == "stop":
            show({"job": a.job, "status": job.stop(aws("sagemaker"), a.job)})
        elif a.cmd == "cleanup":
            show(cleanup(aws("s3"), a.bucket, a.prefix, execute=a.yes))
    except AwsCallError as e:
        print(json.dumps({"aws_error": e.to_dict()}, indent=2), file=sys.stderr)
        return 2
    except (ValueError, TimeoutError, job.CostApprovalError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
