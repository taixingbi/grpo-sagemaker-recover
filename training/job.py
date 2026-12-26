"""Build, validate, submit and stop SageMaker training jobs."""
from __future__ import annotations

import json
import re
from pathlib import Path

from monitoring.aws import AwsCallError, call
from monitoring.jobs import describe
from training.train import load_hyperparameters

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "baseline.json"
STARTUP_ALLOWANCE = 900  # billed download and upload time, which MaxRuntimeInSeconds does not limit; 5 to 6 minutes measured
HARD_MAX_RUNTIME = 3600  # seconds; raising it needs a code review, not only a config edit
MEASURED = ("train_loss", "eval_loss", "grad_norm", "learning_rate", "gpu_peak_gb")
_RUN_ID = re.compile(r"^[a-z0-9]([a-z0-9-]{0,30}[a-z0-9])?$")


class CostApprovalError(RuntimeError):
    """The caller did not approve at least the job's maximum compute cost."""


def load_config(path: Path = CONFIG) -> dict:
    cfg = json.loads(Path(path).read_text())
    validate(cfg, Path(path))
    return cfg


def validate(cfg: dict, path: Path | None = None) -> None:
    problems = []
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", cfg["image"]["digest"]):
        problems.append("image must be pinned by sha256 digest")
    for k in ("model", "dataset"):
        if not re.fullmatch(r"[0-9a-f]{40}", cfg[k]["revision"]):
            problems.append(f"{k} revision must be a full commit hash")
    if cfg["instance_count"] != 1:
        problems.append("Phase 1 allows one instance")
    if not 60 <= cfg["max_runtime_seconds"] <= HARD_MAX_RUNTIME:
        problems.append(f"max_runtime_seconds must be 60 to {HARD_MAX_RUNTIME}")
    if cfg["price_usd_per_hour"] <= 0:
        problems.append("price_usd_per_hour must be positive")
    hp = cfg["hyperparameters"]
    if hp["save_steps"] > hp["max_steps"]:
        problems.append("save_steps exceeds max_steps, so no checkpoint would be written")
    if problems:
        raise ValueError("; ".join(problems))
    parse_hyperparameters({k: str(v) for k, v in hp.items()})


def parse_hyperparameters(raw: dict[str, str]) -> dict:
    """Apply the training script's own validation before paying for a GPU."""
    class Source:  # the only two Path methods load_hyperparameters uses
        exists = staticmethod(lambda: True)
        read_text = staticmethod(lambda: json.dumps(raw))
    return load_hyperparameters(Source)


def max_compute_cost(cfg: dict) -> float:
    """Runtime limit plus start-up allowance at the recorded price. Excludes storage and logs."""
    return cfg["price_usd_per_hour"] * cfg["instance_count"] * (cfg["max_runtime_seconds"] + STARTUP_ALLOWANCE) / 3600


def image_uri(cfg: dict) -> str:
    i = cfg["image"]
    return f"{i['registry']}.dkr.ecr.{cfg['region']}.amazonaws.com/{i['repository']}@{i['digest']}"


def build_request(cfg: dict, *, run_id: str, attempt: int, bucket: str, role_arn: str, inputs_prefix: str) -> dict:
    """CreateTrainingJob request. Attempts of one run share a checkpoint prefix, which is how a resume works."""
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("run_id: 1 to 32 lowercase letters, digits or hyphens, not starting or ending with a hyphen")
    if attempt < 1:
        raise ValueError("attempt starts at 1")
    run = f"s3://{bucket}/runs/{run_id}"
    channel = lambda n: {"ChannelName": n, "InputMode": "File", "DataSource": {"S3DataSource": {  # noqa: E731
        "S3DataType": "S3Prefix", "S3Uri": f"s3://{bucket}/{inputs_prefix}/{n}/", "S3DataDistributionType": "FullyReplicated"}}}
    return {
        "TrainingJobName": f"{cfg['project']}-{run_id}-a{attempt}",
        "RoleArn": role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": image_uri(cfg), "TrainingInputMode": "File",
            "ContainerEntrypoint": ["python3", "/opt/ml/input/data/code/train.py"],
            "MetricDefinitions": [{"Name": m, "Regex": rf'"{m}": (-?[0-9][0-9.]*(?:e[+-]?[0-9]+)?)'} for m in MEASURED],
        },
        "InputDataConfig": [channel(n) for n in ("code", "model", "train")],
        "OutputDataConfig": {"S3OutputPath": f"{run}/output/"},
        "CheckpointConfig": {"S3Uri": f"{run}/checkpoints/", "LocalPath": "/opt/ml/checkpoints"},
        "ResourceConfig": {"InstanceType": cfg["instance_type"], "InstanceCount": cfg["instance_count"], "VolumeSizeInGB": cfg["volume_gb"]},
        "StoppingCondition": {"MaxRuntimeInSeconds": cfg["max_runtime_seconds"]},
        "HyperParameters": {k: str(v) for k, v in cfg["hyperparameters"].items()},
        "Environment": {"HF_HUB_OFFLINE": "1", "HF_HOME": "/tmp/hf", "TOKENIZERS_PARALLELISM": "false"},
        "EnableNetworkIsolation": True,
        "Tags": [{"Key": "Project", "Value": cfg["project"]}, {"Key": "RunId", "Value": run_id}, {"Key": "ManagedBy", "Value": "scripts/sm.py"}],
    }


def submit(sm, cfg: dict, request: dict, *, approved_usd: float | None) -> str:
    """Start a PAID job. Refuses unless `approved_usd` covers the maximum compute cost."""
    limit = max_compute_cost(cfg)
    if approved_usd is None or approved_usd < limit:
        raise CostApprovalError(f"this job can cost up to ${limit:.2f} in compute; approved: {approved_usd}")
    name = request["TrainingJobName"]
    try:
        call(sm, "create_training_job", **request)
    except AwsCallError as e:
        # A lost response may hide a successful create. Names are unique, so look before anyone resubmits.
        if e.http_status is None or e.http_status >= 500:
            try:
                describe(sm, name)
                return name
            except AwsCallError:
                pass
        raise
    return name


def stop(sm, name: str) -> str:
    """Ask SageMaker to stop a job. Harmless if it has already ended."""
    status = describe(sm, name)["TrainingJobStatus"]
    if status == "InProgress":
        call(sm, "stop_training_job", TrainingJobName=name)
        return "Stopping"
    return status
