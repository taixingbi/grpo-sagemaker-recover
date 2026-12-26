"""AWS side of an episode. Tests replace this class with a fake."""
from __future__ import annotations

import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from monitoring import artifacts, jobs, logs, metrics
from monitoring.aws import AwsCallError, call, client
from training import job

BLOCK, PART = 65536, 8 << 20


class Platform:
    def __init__(self, cfg: dict, bucket: str, role_arn: str):
        region = cfg["region"]
        self.cfg, self.bucket, self.role_arn = cfg, bucket, role_arn
        self.sm, self.s3, self.logs, self.cw = (client(s, region) for s in ("sagemaker", "s3", "logs", "cloudwatch"))

    # --- jobs ---
    def running(self) -> list[str]:
        r = call(self.sm, "list_training_jobs", NameContains=self.cfg["project"], MaxResults=20, SortBy="CreationTime", SortOrder="Descending")
        return [j["TrainingJobName"] for j in r["TrainingJobSummaries"] if j["TrainingJobStatus"] in {"InProgress", "Stopping"}]

    def exists(self, name: str) -> bool:
        try:
            jobs.describe(self.sm, name)
            return True
        except AwsCallError as e:
            if e.transient or "not found" not in e.message.lower():
                raise
            return False

    def submit(self, cfg: dict, request: dict) -> None:
        job.submit(self.sm, cfg, request, approved_usd=job.max_compute_cost(cfg))

    def wait(self, name: str, timeout: float) -> dict:
        """Wait for the end, and stop a job whose billed time passes what the budget reserved for it."""
        stop_at = None

        def on_change(d: dict) -> None:
            nonlocal stop_at
            print(time.strftime("%T"), name, d["TrainingJobStatus"], d.get("SecondaryStatus"), flush=True)
            if start := d.get("TrainingStartTime"):  # billing starts here
                stop_at = start.timestamp() + d["StoppingCondition"]["MaxRuntimeInSeconds"] + job.STARTUP_ALLOWANCE

        def sleep(seconds: float) -> None:
            nonlocal stop_at
            if stop_at and time.time() > stop_at:
                print(f"{time.strftime('%T')} {name} stopped: passed its reserved time", flush=True)
                job.stop(self.sm, name)
                stop_at = None
            time.sleep(seconds)

        return jobs.wait(self.sm, name, timeout=timeout, poll=15, on_change=on_change, sleep=sleep)

    def evidence(self, d: dict) -> dict:
        """Everything SageMaker, CloudWatch and S3 show about a finished job."""
        name = d["TrainingJobName"]
        lines: list[dict] = []
        for _ in range(4):  # log delivery can trail the end of the job
            time.sleep(10)
            new = logs.fetch(self.logs, name)
            if new and len(new) == len(lines):
                break
            lines = new
        end = (d.get("TrainingEndTime") or datetime.now(timezone.utc)) + timedelta(minutes=2)
        return {"metadata": jobs.metadata(d), "failure": jobs.failure_evidence(d), "logs": lines, "events": logs.events(lines),
                "instance_metrics": metrics.instance_metrics(self.cw, name, d["CreationTime"], end),
                "checkpoints": artifacts.inspect_checkpoints(self.s3, d["CheckpointConfig"]["S3Uri"]),
                "input_uris": {c["ChannelName"]: c["DataSource"]["S3DataSource"]["S3Uri"] for c in d["InputDataConfig"]}}

    def verify_model(self, d: dict) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            return artifacts.verify_model(self.s3, d["ModelArtifacts"]["S3ModelArtifacts"], Path(tmp))

    # --- S3 ---
    def put_code(self, prefix: str, files: dict[str, bytes]) -> None:
        for n, body in files.items():
            call(self.s3, "put_object", Bucket=self.bucket, Key=f"{prefix}/{n}", Body=body)

    def copy_checkpoint(self, source_run: str, target_run: str, step: int) -> int:
        src, n = f"runs/{source_run}/checkpoints/checkpoint-{step}/", 0
        for o in list(artifacts.list_objects(self.s3, self.bucket, src)):
            call(self.s3, "copy_object", Bucket=self.bucket, Key=o["Key"].replace(f"runs/{source_run}/", f"runs/{target_run}/", 1),
                 CopySource={"Bucket": self.bucket, "Key": o["Key"]})
            n += 1
        return n

    def damage_checkpoint(self, run: str, step: int, offset: float) -> dict:
        """Invert 64 KiB of the weights in place. The size stays the same and the good version is kept by S3."""
        key = f"runs/{run}/checkpoints/checkpoint-{step}/model.safetensors"
        size = call(self.s3, "head_object", Bucket=self.bucket, Key=key)["ContentLength"]
        start = PART + int(offset * (size - 3 * PART))  # keep every multipart part but the last above 5 MiB
        body = bytearray(call(self.s3, "get_object", Bucket=self.bucket, Key=key, Range=f"bytes={start}-{start + PART - 1}")["Body"].read())
        body[:BLOCK] = bytes(b ^ 0xFF for b in body[:BLOCK])
        ref = {"Bucket": self.bucket, "Key": key}
        up = call(self.s3, "create_multipart_upload", **ref)["UploadId"]
        try:
            copy = lambda n, a, b: call(self.s3, "upload_part_copy", **ref, UploadId=up, PartNumber=n, CopySource=ref,  # noqa: E731
                                        CopySourceRange=f"bytes={a}-{b}")["CopyPartResult"]["ETag"]
            tags = [copy(1, 0, start - 1),
                    call(self.s3, "upload_part", **ref, UploadId=up, PartNumber=2, Body=bytes(body))["ETag"],
                    copy(3, start + PART, size - 1)]
            call(self.s3, "complete_multipart_upload", **ref, UploadId=up,
                 MultipartUpload={"Parts": [{"PartNumber": i + 1, "ETag": t} for i, t in enumerate(tags)]})
        except AwsCallError:
            call(self.s3, "abort_multipart_upload", **ref, UploadId=up)
            raise
        return {"file": "model.safetensors", "offset": start, "bytes": BLOCK}

    def restore_checkpoint(self, run: str, step: int) -> dict:
        """Delete the newest version of the damaged object, which makes the previous version current."""
        key = f"runs/{run}/checkpoints/checkpoint-{step}/model.safetensors"
        v = [x for x in call(self.s3, "list_object_versions", Bucket=self.bucket, Prefix=key).get("Versions", []) if x["Key"] == key]
        if len(v) != 2 or not v[0]["IsLatest"]:
            raise RuntimeError(f"expected a damaged and a good version, found {len(v)}")
        call(self.s3, "delete_object", Bucket=self.bucket, Key=key, VersionId=v[0]["VersionId"])
        return {"removed_versions": 1, "file": "model.safetensors"}

    def cleanup(self, prefix: str) -> dict:
        from sm import cleanup
        return cleanup(self.s3, self.bucket, prefix, execute=True)


