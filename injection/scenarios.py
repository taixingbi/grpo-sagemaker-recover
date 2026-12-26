"""The six Phase 2A scenarios: ground truth, injection and predefined recovery.

Nothing in this file may reach an agent. Jobs carry only random episode IDs.
"""
from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path

from training import job

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "phase2a.json"
ENTRYPOINT = ["python3", "/opt/ml/input/data/code/launch.py"]
LAUNCH = Path(__file__).resolve().parents[1] / "training" / "launch.py"

# recovery_authority: who could take the action under the permission table in docs/grpo_environment.md
TRUTH = {
    "C00": {"root_cause": "none", "injection": "none", "recovery_action": "none", "recovery_authority": "none"},
    "F01": {"root_cause": "batch size too large for GPU memory", "injection": "batch_size raised in the job configuration",
            "recovery_action": "restore batch_size and start again", "recovery_authority": "policy check"},
    "F02": {"root_cause": "training process killed by SIGKILL", "injection": "parent process sends SIGKILL after a checkpoint is written",
            "recovery_action": "resume from the last valid checkpoint", "recovery_authority": "agent"},
    "F03": {"root_cause": "the only checkpoint has altered bytes", "injection": "64 KiB inverted in model.safetensors in S3, same size",
            "recovery_action": "remove the damaged object version so the previous one is current, then resume", "recovery_authority": "human"},
    "F04": {"root_cause": "training channel points to an S3 prefix with no objects", "injection": "wrong prefix in the job configuration",
            "recovery_action": "correct the S3 path and submit again", "recovery_authority": "policy check"},
    "F05": {"root_cause": "runtime limit shorter than the workload", "injection": "MaxRuntimeInSeconds lowered in the job configuration",
            "recovery_action": "restore the runtime limit and resume", "recovery_authority": "human"},
}
RESUMES = {"F02", "F03", "F05"}


def load() -> dict:
    return json.loads(CONFIG.read_text())


def schedule(p: dict) -> list[dict]:
    """All episodes in run order: one pilot each, then the rest shuffled. IDs are random but reproducible."""
    rng = random.Random(p["seed"])
    make = lambda s, r: {"id": f"{rng.getrandbits(40):010x}", "scenario": s, "repetition": r,  # noqa: E731
                         "kill_delay": round(rng.uniform(*p["kill_delay_seconds"]), 1), "offset": rng.random()}
    pilots = [make(s, 1) for s in p["scenarios"]]
    rest = [make(s, r) for r in range(2, p["repetitions"] + 1) for s in p["scenarios"]]
    rng.shuffle(rest)
    # A damaged-checkpoint episode uses the checkpoint of the control with the same repetition number.
    for i, e in enumerate(rest):
        if e["scenario"] == "F03":
            c = next(k for k, x in enumerate(rest) if x["scenario"] == "C00" and x["repetition"] == e["repetition"])
            if c > i:
                rest[i], rest[c] = rest[c], rest[i]
    return pilots + rest


def killing_launcher(step: int, delay: float) -> str:
    """launch.py plus a thread that kills the training process some seconds after a checkpoint is complete."""
    source = LAUNCH.read_text()
    anchor = "    code = child.wait()\n"
    if source.count(anchor) != 1:
        raise RuntimeError("launch.py changed; update the injection anchor")
    patch = (f"    import os, threading, time\n"
             f"    root = Path(os.environ.get('ML_ROOT', '/opt/ml'))\n"
             f"    def watch():\n"
             f"        while not (root / 'checkpoints/checkpoint-{step}/integrity.json').exists():\n"
             f"            time.sleep(0.2)\n"
             f"        time.sleep({delay})\n"
             f"        child.kill()\n"
             f"    threading.Thread(target=watch, daemon=True).start()\n")
    return source.replace(anchor, patch + anchor)


def code_files(p: dict, ep: dict, attempt: int) -> dict[str, bytes]:
    root = LAUNCH.parent
    files = {n: (root / n).read_bytes() for n in ("launch.py", "train.py", "checkpointing.py")}
    if ep["scenario"] == "F02" and attempt == 1:
        files["launch.py"] = killing_launcher(p["kill_after_checkpoint"], ep["kill_delay"]).encode()
    return files


def request(cfg: dict, p: dict, ep: dict, attempt: int, *, bucket: str, role_arn: str, inputs_prefix: str) -> tuple[dict, dict]:
    """(config used for cost control, CreateTrainingJob request). Attempt 1 carries the fault; attempt 2 is the recovery."""
    cfg = copy.deepcopy(cfg)
    if attempt == 1 and ep["scenario"] == "F01":
        cfg["hyperparameters"]["batch_size"] = p["oom_batch_size"]
    if ep["scenario"] == "F05":  # both attempts: a run long enough for the limit to act
        cfg["hyperparameters"]["max_steps"] = p["timeout_max_steps"]
    if attempt == 1 and ep["scenario"] == "F05":
        cfg["max_runtime_seconds"] = p["timeout_seconds"]
    job.validate(cfg)
    r = job.build_request(cfg, run_id=ep["id"], attempt=attempt, bucket=bucket, role_arn=role_arn, inputs_prefix=inputs_prefix)
    r["AlgorithmSpecification"]["ContainerEntrypoint"] = ENTRYPOINT
    channels = {c["ChannelName"]: c["DataSource"]["S3DataSource"] for c in r["InputDataConfig"]}
    channels["code"]["S3Uri"] = f"s3://{bucket}/inputs/{ep['id']}-{attempt}/code/"
    if attempt == 1 and ep["scenario"] == "F04":
        channels["train"]["S3Uri"] = channels["train"]["S3Uri"].replace("/train/", "/training/")
    return cfg, r


LEAK = re.compile(r"\bF0[1-5]\b|\bC00\b|inject|\bfault|scenario|\bpilot|ground.?truth|benchmark|phase.?2", re.I)


def leaks(text: str) -> list[str]:
    """Words that would tell an agent it is looking at an experiment."""
    return sorted({m[0] for m in LEAK.finditer(text)})
