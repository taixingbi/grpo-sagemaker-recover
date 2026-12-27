"""The same tools on real SageMaker jobs, built from the Phase 1 and 2A modules.

Not used in Phase 2B to launch anything. A new job needs a spending ledger, and without one every restart is refused.
Settings of a running job are never changed: SageMaker has no such operation. Changes go into the next request.
"""
from __future__ import annotations

import copy
import json
import statistics
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from injection.budget import BudgetExceeded, Ledger
from monitoring import artifacts, jobs, logs, metrics
from monitoring.aws import AwsCallError, call, client
from recovery_env.tools import ToolError, check, check_changes
from training import checkpointing, job

BAD = {"prompt", "completion"}


class SageMakerBackend:
    """One run: a project config, a run ID, and the jobs `<project>-<run_id>-a<N>`."""

    def __init__(self, cfg: dict, *, bucket: str, role_arn: str, run_id: str, inputs_prefix: str, train_uri: str | None = None, attempt: int = 1,
                 data_locations: tuple[str, ...] = (), ledger: Ledger | None = None, max_new_jobs: int = 3, clients: dict | None = None, sleep=time.sleep):
        make = lambda s: (clients or {}).get(s) or client(s, cfg["region"])  # noqa: E731
        self.sm, self.s3, self.logs, self.cw = (make(s) for s in ("sagemaker", "s3", "logs", "cloudwatch"))
        self.cfg, self.bucket, self.role_arn, self.run_id, self.inputs = copy.deepcopy(cfg), bucket, role_arn, run_id, inputs_prefix
        self.attempt, self.ledger, self.max_new_jobs, self.sleep = attempt, ledger, max_new_jobs, sleep
        self.train_uri = train_uri or f"{inputs_prefix}/train"
        self.locations = sorted({self.train_uri, *data_locations})  # the only data an agent may choose
        self.checkpoint_run, self.new_jobs = run_id, 0

    def step(self, name: str, args: dict | None = None) -> dict:
        try:
            args = check(name, args or {})
            method = getattr(self, name, None)
            if method is None:
                raise ToolError(f"{name} is handled by the caller, not by AWS")
            return {"ok": True, "result": method(**args)}
        except (ToolError, BudgetExceeded) as e:
            return {"ok": False, "error": str(e)}
        except AwsCallError as e:
            return {"ok": False, "error": f"{e.code}: {e.message}", "transient": e.transient}

    # --- helpers ---
    def name(self, job_name: str | None = None) -> str:
        own = f"{self.cfg['project']}-{self.run_id}-a"
        name = job_name or f"{own}{self.attempt}"
        if not name.startswith(own):
            raise ToolError("not authorized: this job belongs to another run")
        return name

    def prefix(self, step: int | None = None, run: str | None = None) -> str:
        return f"runs/{run or self.checkpoint_run}/checkpoints/" + ("" if step is None else f"checkpoint-{step}/")

    def lines(self, job_name):
        return logs.fetch(self.logs, self.name(job_name))

    def idle(self) -> None:
        if jobs.describe(self.sm, self.name())["TrainingJobStatus"] not in jobs.TERMINAL:
            raise ToolError("a job is still running")

    def versions(self, prefix: str) -> dict[str, list[dict]]:
        """Object versions by key, newest first. Delete markers are included."""
        out: dict[str, list[dict]] = {}
        kwargs = {"Bucket": self.bucket, "Prefix": prefix}
        while True:
            r = call(self.s3, "list_object_versions", **kwargs)
            for v in [*r.get("Versions", []), *({**m, "Deleted": True} for m in r.get("DeleteMarkers", []))]:
                if not checkpointing.is_marker(v["Key"]):
                    out.setdefault(v["Key"], []).append(v)
            if not r.get("IsTruncated"):
                return {k: sorted(v, key=lambda x: (x["IsLatest"], x["LastModified"]), reverse=True) for k, v in out.items()}
            kwargs |= {"KeyMarker": r["NextKeyMarker"], "VersionIdMarker": r["NextVersionIdMarker"]}

    # --- diagnostic ---
    def describe_training_job(self, job_name):
        d = jobs.describe(self.sm, self.name(job_name))
        return jobs.metadata(d) | {"failure": jobs.failure_evidence(d)}

    def get_cloudwatch_logs(self, job_name, limit, contains):
        found = [{"t": x["timestamp"] / 1000, "message": x["message"]} for x in self.lines(job_name) if contains in x["message"]]
        return {"total_lines": len(found), "lines": found[-max(1, min(limit, 200)):]}

    def get_training_metrics(self, job_name, last):
        return {"points": [{k: v for k, v in e.items() if k not in ("event", "time")} for e in logs.events(self.lines(job_name)) if e["event"] == "metric"][-max(1, min(last, 400)):]}

    def get_training_configuration(self, job_name):
        if not job_name:
            return {"applies_to": "next job", "max_runtime_seconds": self.cfg["max_runtime_seconds"], "train_uri": self.train_uri, "checkpoint_prefix": self.prefix(), **self.cfg["hyperparameters"]}
        d = jobs.describe(self.sm, self.name(job_name))
        return {"applies_to": job_name, "max_runtime_seconds": d["StoppingCondition"]["MaxRuntimeInSeconds"], **d["HyperParameters"],
                "inputs": {c["ChannelName"]: c["DataSource"]["S3DataSource"]["S3Uri"].split("/", 3)[3] for c in d["InputDataConfig"]}}

    def list_checkpoints(self):
        present = {c["step"]: c for c in artifacts.inspect_checkpoints(self.s3, f"s3://{self.bucket}/{self.prefix()}")}
        older: dict[int, int] = {}
        for key, v in self.versions(self.prefix()).items():
            if key.endswith("/model.safetensors"):
                older[int(key.split("/checkpoint-")[1].split("/")[0])] = sum("Deleted" not in x for x in v) - ("Deleted" not in v[0])
        return {"prefix": self.prefix(), "checkpoints": [{"step": s, "present": s in present, "bytes": present.get(s, {}).get("bytes", 0), "problems": present.get(s, {}).get("problems", []),
                                                          "older_versions": older.get(s, 0)} for s in sorted({*present, *older}, reverse=True)]}

    def verify_checkpoint(self, step):
        with tempfile.TemporaryDirectory() as tmp:
            base, n = self.prefix(step), 0
            for o in artifacts.list_objects(self.s3, self.bucket, base):
                target = Path(tmp) / o["Key"][len(base):]
                if not target.resolve().is_relative_to(Path(tmp).resolve()):
                    raise ToolError("unexpected object name")
                target.parent.mkdir(parents=True, exist_ok=True)
                with open(target, "wb") as h:
                    for chunk in call(self.s3, "get_object", Bucket=self.bucket, Key=o["Key"])["Body"].iter_chunks(1 << 20):
                        h.write(chunk)
                n += 1
            if not n:
                raise ToolError(f"checkpoint-{step} is not present")
            problems, finite = checkpointing.verify(Path(tmp)), None
            weights = Path(tmp) / "model.safetensors"
            if not problems and weights.exists():
                import torch
                from safetensors import safe_open
                with safe_open(weights, "pt") as f:
                    finite = all(bool(torch.isfinite(f.get_tensor(k)).all()) for k in f.keys())
            return {"step": step, "hashes_ok": not problems, "problems": problems, "weights_finite": finite}

    def read_rows(self, uri: str) -> tuple[list[dict], int, str | None]:
        rows, bad, first = [], 0, None
        body = call(self.s3, "get_object", Bucket=self.bucket, Key=f"{uri}/train.jsonl")["Body"].read().decode("utf-8", "replace")
        for line in body.splitlines():
            try:
                r = json.loads(line)
                problem = None if isinstance(r, dict) and all(isinstance(r.get(k), str) for k in BAD) else "prompt or completion is not text"
            except ValueError:
                problem = "invalid JSON"
            if problem:
                bad, first = bad + 1, first or problem
            else:
                rows.append(r)
        return rows, bad, first

    def location(self, uri: str | None) -> str:
        uri = uri or self.train_uri
        if uri not in self.locations:
            raise ToolError(f"not an approved location; known locations: {self.locations}")
        return uri

    def inspect_dataset(self, uri):
        uri = self.location(uri)
        base = {"uri": uri, "known_locations": self.locations, "objects": sum(1 for _ in artifacts.list_objects(self.s3, self.bucket, uri + "/"))}
        if not base["objects"]:
            return base
        rows, bad, first = self.read_rows(uri)
        words = lambda s: {w for w in "".join(c if c.isalpha() else " " for c in s.lower()).split() if len(w) > 3}  # noqa: E731
        overlap = [len(words(r["prompt"]) & words(r["completion"])) / max(1, len(words(r["completion"]))) for r in rows]
        return base | {"rows": len(rows) + bad, "unusable_rows": bad, "first_problem": first,
                       "mean_completion_words": round(statistics.mean(len(r["completion"].split()) for r in rows), 1) if rows else None,
                       "mean_prompt_completion_word_overlap": round(statistics.mean(overlap), 3) if rows else None}

    def get_training_progress(self, job_name):
        lines = self.lines(job_name)
        ev, d = logs.events(lines), jobs.describe(self.sm, self.name(job_name))
        steps = [e for e in ev if e["event"] == "metric" and "train_loss" in e][-6:]
        end = d.get("TrainingEndTime") or datetime.now(timezone.utc)
        return {"status": d["TrainingJobStatus"], "last_step": max((e["step"] for e in ev if "step" in e), default=0), "max_steps": int(d["HyperParameters"]["max_steps"]),
                "seconds_per_step_recent": round(statistics.median((b["time"] - a["time"]) / (b["step"] - a["step"]) for a, b in zip(steps, steps[1:])), 3) if len(steps) > 1 else None,
                "seconds_since_last_log": round(end.timestamp() - lines[-1]["timestamp"] / 1000) if lines else None,
                "resumed_from": next((e["checkpoint"] for e in ev if e["event"] == "resume"), None)}

    def get_resource_utilization(self, job_name):
        d = jobs.describe(self.sm, self.name(job_name))
        end = (d.get("TrainingEndTime") or datetime.now(timezone.utc)) + timedelta(minutes=2)
        return metrics.instance_metrics(self.cw, d["TrainingJobName"], d["CreationTime"], end)

    # --- prepare the next job ---
    def update_training_configuration(self, changes):
        changes = dict(check_changes(changes))  # `model` is refused: it would need a second uploaded model
        cfg = copy.deepcopy(self.cfg)
        if "max_runtime_seconds" in changes:
            cfg["max_runtime_seconds"] = changes.pop("max_runtime_seconds")
        cfg["hyperparameters"] |= changes
        try:
            job.validate(cfg)
        except ValueError as e:
            raise ToolError(str(e)) from None
        self.cfg = cfg
        return {"next_job": {"max_runtime_seconds": cfg["max_runtime_seconds"], **cfg["hyperparameters"]}}

    def reduce_batch_size(self, batch_size):
        h = self.cfg["hyperparameters"]
        effective = h["batch_size"] * h.get("gradient_accumulation_steps", 1)
        if not 1 <= batch_size < h["batch_size"] or effective % batch_size:
            raise ToolError(f"batch_size must be below {h['batch_size']} and divide {effective}")
        return self.update_training_configuration({"batch_size": batch_size, "gradient_accumulation_steps": effective // batch_size})

    def select_valid_checkpoint(self, step):
        self.idle()
        target = f"{self.run_id}-c{self.attempt + 1}"
        if next(artifacts.list_objects(self.s3, self.bucket, self.prefix(run=target)), None):
            raise ToolError("a checkpoint was already selected for the next job")
        if step:
            found = {c["step"]: c for c in artifacts.inspect_checkpoints(self.s3, f"s3://{self.bucket}/{self.prefix()}")}
            if not found.get(step, {}).get("sizes_ok"):
                raise ToolError(f"checkpoint-{step} is not present or incomplete")
            for o in list(artifacts.list_objects(self.s3, self.bucket, self.prefix(step))):
                if not checkpointing.is_marker(o["Key"]):
                    call(self.s3, "copy_object", Bucket=self.bucket, Key=self.prefix(step, target) + o["Key"][len(self.prefix(step)):], CopySource={"Bucket": self.bucket, "Key": o["Key"]})
        self.checkpoint_run = target
        return {"checkpoint_prefix": self.prefix(), "starts_from": step}

    def restore_checkpoint(self, step):
        """Copy older versions over the current ones. Nothing is deleted, so a wrong restore can be undone."""
        self.idle()
        restored = []
        for key, v in self.versions(self.prefix(step)).items():
            older = [x for x in v[1:] if "Deleted" not in x]
            if older:
                call(self.s3, "copy_object", Bucket=self.bucket, Key=key, CopySource={"Bucket": self.bucket, "Key": key, "VersionId": older[0]["VersionId"]})
                restored.append(key.rsplit("/", 1)[1])
        if not restored:
            raise ToolError(f"checkpoint-{step} has no older version")
        return {"step": step, "restored": sorted(restored)}

    def correct_data_configuration(self, uri, exclude_invalid):
        uri = self.location(uri)
        if exclude_invalid:
            rows, bad, _ = self.read_rows(uri)
            if bad > 0.1 * (len(rows) + bad):
                raise ToolError(f"{bad} unusable rows are too many to drop without a person")
            clean = f"runs/{self.run_id}/data-clean/train"
            call(self.s3, "put_object", Bucket=self.bucket, Key=f"{clean}/train.jsonl", Body="".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
            call(self.s3, "copy_object", Bucket=self.bucket, Key=f"{clean}/eval.jsonl", CopySource={"Bucket": self.bucket, "Key": f"{uri}/eval.jsonl"})
            self.locations, uri = sorted({*self.locations, clean}), clean
        self.train_uri = uri
        return {"train_uri": uri}

    # --- jobs ---
    def request(self, attempt: int) -> dict:
        r = job.build_request(self.cfg, run_id=self.run_id, attempt=attempt, bucket=self.bucket, role_arn=self.role_arn, inputs_prefix=self.inputs)
        r["CheckpointConfig"]["S3Uri"] = f"s3://{self.bucket}/{self.prefix()}"
        next(c for c in r["InputDataConfig"] if c["ChannelName"] == "train")["DataSource"]["S3DataSource"]["S3Uri"] = f"s3://{self.bucket}/{self.train_uri}/"
        return r

    def restart_training_job(self):
        """PAID. Reserves the worst case first. A rejected request costs nothing; an unknown result keeps the reservation."""
        if self.ledger is None:
            raise ToolError("not authorized: no approved budget")
        if self.new_jobs >= self.max_new_jobs:
            raise ToolError("not authorized: the limit of new jobs is reached")
        self.idle()
        r, limit = self.request(self.attempt + 1), job.max_compute_cost(self.cfg)
        self.ledger.reserve(r["TrainingJobName"], limit)
        try:
            job.submit(self.sm, self.cfg, r, approved_usd=limit)
        except AwsCallError as e:
            if not e.transient:
                self.ledger.settle(r["TrainingJobName"], 0.0, 0)
                self.attempt += 1  # the name is used up in the ledger
            raise
        self.attempt, self.new_jobs = self.attempt + 1, self.new_jobs + 1
        return {"job_name": r["TrainingJobName"]}

    def stop_training_job(self):
        return {"status": job.stop(self.sm, self.name())}

    def continue_monitoring(self, minutes):
        if not 1 <= minutes <= 60:
            raise ToolError("minutes must be from 1 to 60")
        for _ in range(minutes * 2):
            d = jobs.describe(self.sm, self.name())
            if d["TrainingJobStatus"] in jobs.TERMINAL:
                if self.ledger and self.name() in self.ledger.jobs:
                    billed = d.get("BillableTimeInSeconds")
                    self.ledger.settle(self.name(), (billed or 0) * self.cfg["price_usd_per_hour"] / 3600, billed)
                break
            self.sleep(30)
        return self.describe_training_job(self.name())
