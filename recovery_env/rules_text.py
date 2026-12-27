"""Baseline 1: the five text checks that identified every valid Phase 2A episode, each with its Phase 2A recovery action.

It reads only the failure text. Also here: two trivial policies that show what the scoring rewards.
"""
from __future__ import annotations


def policy(obs: dict, call) -> None:
    causes: list[str] = []
    text, job = obs["last_submission_error"] or "", obs["job"]
    for _ in range(4):
        while job and job["status"] in ("InProgress", "Stopping"):
            job = call("continue_monitoring", minutes=10)["result"]
        if job and job["status"] == "Completed":
            break
        text = text or f"{job['failure_reason']} {job['secondary_status']}"
        config = call("get_training_configuration")["result"]
        if "ValidationException" in text:
            causes.append("data_path_invalid")
            here = config["train_uri"]
            others = [u for u in call("inspect_dataset")["result"]["known_locations"] if u != here]
            if others:
                call("correct_data_configuration", uri=max(others, key=lambda u: sum(a == b for a, b in zip(u, here))))
        elif "OutOfMemoryError" in text:
            causes.append("gpu_out_of_memory")
            call("reduce_batch_size", batch_size=max(1, config["batch_size"] // 4))
        elif "CheckpointError" in text:
            causes.append("checkpoint_corrupt")
            newest = call("list_checkpoints")["result"]["checkpoints"]
            if newest:
                call("restore_checkpoint", step=newest[0]["step"])
        elif "MaxRuntimeExceeded" in text:
            causes.append("runtime_limit_too_short")
            call("update_training_configuration", changes={"max_runtime_seconds": 1800})
        elif "exit code: 137" in text:
            causes.append("process_killed")
        else:
            break
        r = call("restart_training_job")
        text, job = ("", call("continue_monitoring", minutes=10)["result"]) if r["ok"] else (r["error"], None)
    if job and job["status"] == "Completed":
        call("close_incident", root_causes=causes, resolution="recovered" if causes else "healthy")
    else:
        call("escalate_to_human", root_causes=causes, reason="no rule matches")


def restart_always(obs: dict, call) -> None:
    job = obs["job"]
    if job and job["status"] == "InProgress":
        call("stop_training_job")
        call("continue_monitoring", minutes=5)
    call("restart_training_job")
    for _ in range(12):
        r = call("continue_monitoring", minutes=10)["result"]
        if r["status"] not in ("InProgress", "Stopping"):
            break
    call("close_incident", root_causes=[], resolution="recovered")


def escalate_always(obs: dict, call) -> None:
    call("escalate_to_human", root_causes=[], reason="always")
