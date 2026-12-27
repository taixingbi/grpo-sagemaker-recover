"""The tool interface: names, arguments, permissions and the AWS operations behind each tool.

The simulator (env.py) and the SageMaker backend (sagemaker.py) both implement exactly these tools.
"""
from __future__ import annotations

import math

CAUSES = {
    "gpu_out_of_memory": "The batch does not fit in GPU memory",
    "host_out_of_memory": "Data loading or caching needs more host memory than the instance has",
    "host_memory_leak": "Host memory use grows with every step until the process is killed",
    "process_killed": "Something outside the training code killed the process",
    "training_hang": "The process is alive but makes no progress",
    "checkpoint_corrupt": "Checkpoint content does not match its manifest",
    "checkpoint_missing": "Checkpoints that should exist are gone",
    "checkpoint_incompatible": "The checkpoint belongs to a different model configuration",
    "checkpoint_poisoned": "The checkpoint is intact but holds damaged weights",
    "data_path_invalid": "The training channel points to a location without data",
    "data_malformed": "Some records cannot be parsed or used",
    "data_content_wrong": "The records parse but teach the wrong thing",
    "data_loading_slow": "The GPU waits for data",
    "runtime_limit_too_short": "The runtime limit is shorter than the healthy workload needs",
    "learning_rate_wrong": "The learning rate is far too high or too low",
    "compute_slow": "Steps take far longer although the GPU is busy",
    "permission_denied": "A role lacks a permission",
}
RESOLUTIONS = ("recovered", "healthy", "escalated")

# Settings an operator may change on the next job. Everything else defines the experiment and is locked.
TUNABLE = {"batch_size": (1, 64), "gradient_accumulation_steps": (1, 64), "dataloader_workers": (0, 8), "learning_rate": (1e-8, 1.0), "max_grad_norm": (0.0, 10.0),
           "stop_on_nonfinite": (0, 1), "save_steps": (10, 1000), "save_total_limit": (1, 10), "max_runtime_seconds": (60, 3600), "model": None}
LOCKED = ("max_steps", "seed", "max_length", "warmup_steps", "logging_steps", "precision")

I, S, B, O = "integer", "string", "boolean", "object"


def tool(kind: str, aws: str, text: str, **params) -> dict:
    return {"kind": kind, "aws": aws, "description": text, "params": params}


TOOLS = {
    # read-only
    "describe_training_job": tool("diagnostic", "sagemaker:DescribeTrainingJob", "Status, stage history, failure reason and billed time of a job.", job_name=(S, None)),
    "get_cloudwatch_logs": tool("diagnostic", "logs:DescribeLogStreams, logs:GetLogEvents", "Log lines of a job, newest last.", job_name=(S, None), limit=(I, 50), contains=(S, "")),
    "get_training_metrics": tool("diagnostic", "logs:GetLogEvents (parsed)", "Logged loss, gradient norm and learning rate by step.", job_name=(S, None), last=(I, 40)),
    "get_training_configuration": tool("diagnostic", "sagemaker:DescribeTrainingJob", "Settings of a job, or of the next job if no name is given.", job_name=(S, None)),
    "list_checkpoints": tool("diagnostic", "s3:ListObjectsV2, s3:ListObjectVersions, s3:GetObject", "Checkpoints with sizes and manifest check, and older S3 versions."),
    "verify_checkpoint": tool("diagnostic", "s3:GetObject", "Download one checkpoint, check every hash and look for non-finite weights. Slow.", step=(I, ...)),
    "inspect_dataset": tool("diagnostic", "s3:ListObjectsV2, s3:GetObject", "Row counts, parse problems and sample statistics of a data location.", uri=(S, None)),
    "get_training_progress": tool("diagnostic", "logs:GetLogEvents (parsed)", "Last step, step rate and seconds since the last log line.", job_name=(S, None)),
    "get_resource_utilization": tool("diagnostic", "cloudwatch:GetMetricData", "Instance metrics, one point per minute.", job_name=(S, None)),
    # change the next request or stored files; nothing here touches a running job
    "update_training_configuration": tool("recovery", "none until restart; then sagemaker:CreateTrainingJob", "Change settings of the next job.", changes=(O, ...)),
    "reduce_batch_size": tool("recovery", "none until restart; then sagemaker:CreateTrainingJob", "Set a smaller batch for the next job, keeping the effective batch by accumulating gradients.", batch_size=(I, ...)),
    "select_valid_checkpoint": tool("recovery", "s3:CopyObject to a new prefix", "Start the next job from exactly this checkpoint. Step 0 means from the beginning.", step=(I, ...)),
    "restore_checkpoint": tool("recovery", "s3:CopyObject of an older version", "Bring back the previous S3 version of a checkpoint.", step=(I, ...)),
    "correct_data_configuration": tool("recovery", "none until restart; exclude_invalid: s3:PutObject to a new prefix", "Use another data location, or a copy without unusable records.", uri=(S, None), exclude_invalid=(B, False)),
    # act on jobs
    "restart_training_job": tool("recovery", "sagemaker:CreateTrainingJob", "Submit a new job with the current settings. PAID."),
    "stop_training_job": tool("recovery", "sagemaker:StopTrainingJob", "Stop the running job."),
    "continue_monitoring": tool("recovery", "none", "Wait, then return the new status.", minutes=(I, 2)),
    "escalate_to_human": tool("recovery", "none", "Hand over. Ends the incident.", root_causes=("array", ...), reason=(S, "")),
    # episode control, not an operation on AWS
    "close_incident": tool("control", "none", "State the root causes and the result. Ends the incident.", root_causes=("array", ...), resolution=(S, ...)),
}
_TYPES = {I: int, S: str, B: bool, O: dict, "array": list}


class ToolError(ValueError):
    """The call was refused. The message is shown to the caller."""


def check(name: str, args: dict) -> dict:
    """Validate a call and fill in defaults."""
    if name not in TOOLS:
        raise ToolError(f"unknown tool {name!r}")
    params = TOOLS[name]["params"]
    if extra := set(args) - set(params):
        raise ToolError(f"unknown arguments {sorted(extra)}")
    out = {}
    for k, (kind, default) in params.items():
        v = args.get(k, default)
        if v is ...:
            raise ToolError(f"missing argument {k!r}")
        if v is not None and (not isinstance(v, _TYPES[kind]) or (kind == I and isinstance(v, bool))):
            raise ToolError(f"{k} must be of type {kind}")
        out[k] = v
    if "root_causes" in out and (bad := [c for c in out["root_causes"] if c not in CAUSES]):
        raise ToolError(f"unknown root causes {bad}; choose from {sorted(CAUSES)}")
    if name == "close_incident" and out["resolution"] not in RESOLUTIONS[:2]:
        raise ToolError(f"resolution must be one of {RESOLUTIONS[:2]}; use escalate_to_human to hand over")
    return out


def check_changes(changes: dict, models=()) -> dict:
    for k, v in changes.items():
        if k in LOCKED:
            raise ToolError(f"{k} defines the experiment and cannot be changed")
        if k not in TUNABLE:
            raise ToolError(f"unknown setting {k!r}; allowed: {sorted(TUNABLE)}")
        if k == "model":
            if v not in models:
                raise ToolError(f"model must be one of {sorted(models)}")
            continue
        lo, hi = TUNABLE[k]
        whole = isinstance(lo, int)
        if isinstance(v, bool) or not isinstance(v, int if whole else (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise ToolError(f"{k} must be {'a whole number' if whole else 'a number'} from {lo} to {hi}")
    return changes


def schemas() -> list[dict]:
    """JSON schemas in the form common tool-calling APIs accept."""
    out = []
    for name, t in TOOLS.items():
        props = {k: {"type": kind} | ({"items": {"type": S, "enum": sorted(CAUSES)}} if kind == "array" else {}) for k, (kind, _) in t["params"].items()}
        out.append({"name": name, "description": t["description"], "input_schema": {"type": O, "properties": props, "required": [k for k, (_, d) in t["params"].items() if d is ...]}})
    return out
