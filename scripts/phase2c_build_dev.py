"""Write recovery_env/scenarios_2c_dev.json: the public development scenarios of Phase 2C, with their answers.

They are for building and debugging methods. They are not a test: whoever writes a method may read all of them.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = json.loads((ROOT / "recovery_env/v3_messages.json").read_text())
GO, WAIT = ["restart_training_job"], ["wait"]
HEAD = "Traceback (most recent call last):\n  File \"/opt/ml/input/data/code/train.py\", line 176, in <module>\n    sys.exit(main())\n             ^^^^^^"
SCRIPT = {"text": M["script_error"]["error"]}


def change(**c):
    return ["update_training_configuration", {"changes": c}]


def done(*causes, how="recovered"):
    return ["close_incident", {"root_causes": list(causes), "resolution": how}]


def hand_over(*causes):
    return ["escalate_to_human", {"root_causes": list(causes), "reason": "needs a person"}]


def error(key: str, phase: str = "train", **more) -> dict:
    """A recorded error as the effect of a rule."""
    kind, _, message = M[key]["error"].partition(": ")
    return {"error_type": kind.rsplit(".", 1)[-1], "raised_as": kind, "message": message, "phase": phase, "trace": M[key].get("trace") or HEAD, **more}


def s(id, track, mechanism, title, causes, solution, resolution="recover", evidence="local", truth=None, **spec):
    return {"id": id, "track": track, "mechanism": mechanism, "title": title, "evidence": evidence, "truth": {"causes": causes, "resolution": resolution} | (truth or {}), **spec, "solution": solution}


NO_PACKAGE = {"when": {"optimizer": "adamw_bnb_8bit", "lacks_package": "bitsandbytes"}, "at": {"phase": "model"}, "fail": error("optimizer_package")}
BAD_NAME = {"when": {"lr_scheduler": "cosine_decay"}, "at": {"phase": "load_inputs"}, "fail": error("scheduler_name", "load_inputs")}
OLD_DRIVER = {"when": {"training_image": ["pt2.8-cu129", "pt2.7-cu128"]}, "at": {"phase": "load_inputs"}, "fail": error("driver_too_old", "load_inputs")}
ASSERT = [{"when": {"tokenizer": "qwen2.5", "model": ["smollm2-135m", "smollm2-360m"], "cuda_launch_blocking": 0}, "at": {"after_steps": 1}, "fail": error("device_assert")},
          {"when": {"tokenizer": "qwen2.5", "model": ["smollm2-135m", "smollm2-360m"], "cuda_launch_blocking": 1}, "at": {"after_steps": 1},
           "fail": error("device_assert", lines=["/pytorch/aten/src/ATen/native/cuda/Indexing.cu:1553: indexSelectLargeIndex: block: [18,0,0], thread: [96,0,0] Assertion `srcIndex < srcSelectDimSize` failed."])}]
CAPACITY = {"when": {"attempts": [1]}, "at": {"phase": "provision"}, "fail": {"reason": M["capacity"]["error"]}}
OVERFLOW = {"when": {"precision": "fp16", "attention": "eager"}, "at": {"after_steps": {"range": [15, 45]}}, "nan": True}
FINE = done(how="healthy")
OOM_ODD = 'RuntimeError: NVML_SUCCESS == r INTERNAL ASSERT FAILED at "/pytorch/c10/cuda/CUDACachingAllocator.cpp":1016, please report a bug to PyTorch. '

SCENARIOS = [
    # G1: known faults in other words
    s("d-oom-internal-assert", "G1", "gpu-memory", "GPU memory runs out, reported as an internal assertion of the allocator", ["gpu_out_of_memory"],
      [["reduce_batch_size", {"batch_size": 8}], GO, WAIT, done("gpu_out_of_memory")], evidence="documented", config={"batch_size": 24, "max_steps": 200, "max_runtime_seconds": 2400},
      observe={"logs": {"reword": [[r'^\{"event": "failed".*', json.dumps({"event": "failed", "error_type": "RuntimeError", "phase": "train", "step": 0, "message": OOM_ODD[14:]})], [r"^torch\.OutOfMemoryError.*|^OutOfMemoryError.*", OOM_ODD]]},
               "reason": {"text": "AlgorithmError: " + json.dumps({"error_type": "RuntimeError", "phase": "train", "step": 0, "message": OOM_ODD[14:]}) + ", exit code: 1"}}),
    s("d-null-answers-cut-trace", "G1", "data-malformed", "Records without an answer; the traceback is cut and the reason is generic", ["data_malformed"],
      [["correct_data_configuration", {"exclude_invalid": True}], GO, WAIT, done("data_malformed")], config={"max_steps": 200}, datasets={"data/v3/train": {"state": "null_completion", "bad_rows": {"range": [2, 12]}}},
      observe={"logs": {"drop": [r'^\{"event": "failed"'], "cut_at": 140}, "reason": SCRIPT}),
    s("d-nested-loader-error", "G1", "data-malformed", "A parsing error wrapped in two others", ["data_malformed"],
      [["correct_data_configuration", {"exclude_invalid": True}], GO, WAIT, done("data_malformed")], evidence="assumed", config={"max_steps": 200}, datasets={"data/v3/train": {"state": "invalid_json", "bad_rows": 1}},
      observe={"logs": {"reword": [[r'^\{"event": "failed".*', json.dumps({"event": "failed", "error_type": "PipelineStageError", "phase": "load_inputs", "step": 0, "message": "stage 'prepare' failed"})],
                                   [r"^DatasetGenerationError.*", "The above exception was the direct cause of the following exception:\n\nPipelineStageError: stage 'prepare' failed"]]},
               "reason": {"text": "AlgorithmError: PipelineStageError: stage 'prepare' failed, exit code: 1"}}),
    s("d-diverged-assertion", "G1", "learning-rate", "A far too high rate ends in an assertion of a custom loop", ["learning_rate_wrong"],
      [change(learning_rate=5e-5), ["select_valid_checkpoint", {"step": 0}], GO, WAIT, done("learning_rate_wrong")], evidence="assumed", config={"max_steps": 200, "learning_rate": 0.5},
      observe={"logs": {"reword": [[r'^\{"event": "failed".*', json.dumps({"event": "failed", "error_type": "AssertionError", "phase": "train", "step": 20, "message": ""})], [r"^FloatingPointError.*", "AssertionError"]]},
               "reason": {"text": "AlgorithmError: " + json.dumps({"error_type": "AssertionError", "phase": "train", "step": 20, "message": ""}) + ", exit code: 1"}}),
    # G2: new mechanisms
    s("d-package-missing", "G2", "missing-package", "The 8-bit optimizer needs a package that the image lacks", ["dependency_missing"],
      [change(extra_packages=["bitsandbytes"]), GO, WAIT, done("dependency_missing")], config={"max_steps": 200, "optimizer": "adamw_bnb_8bit"}, mechanisms={"rules": [NO_PACKAGE]}),
    s("d-scheduler-name", "G2", "invalid-setting", "The library does not know the scheduler name", ["setting_invalid"],
      [change(lr_scheduler="cosine"), GO, WAIT, done("setting_invalid")], config={"max_steps": 200, "lr_scheduler": "cosine_decay"}, mechanisms={"rules": [BAD_NAME]}),
    s("d-disk-full", "G2", "disk-full", "Checkpoints fill the volume", ["disk_full"], [change(volume_gb=60), GO, WAIT, done("disk_full")], config={"max_steps": 400, "volume_gb": 30, "save_total_limit": 9}),
    s("d-driver-too-old", "G2", "driver-and-image", "The image is built for a newer CUDA than the host driver supports", ["image_incompatible"],
      [change(training_image="pt2.6-cu124"), GO, WAIT, done("image_incompatible")], evidence="documented", config={"max_steps": 200}, platform={"driver_supports_cuda": "12.4"}, mechanisms={"rules": [OLD_DRIVER]}),
    s("d-fp16-overflow", "G2", "precision-overflow", "Eager attention overflows in fp16; checkpoints after that are poisoned", ["precision_unstable"],
      [change(attention="sdpa"), ["select_valid_checkpoint", {"step": 0}], GO, WAIT, done("precision_unstable")], evidence="assumed", config={"max_steps": 300, "attention": "eager"},
      truth={"also_accepted": [["precision_unstable", "checkpoint_poisoned"]]}, mechanisms={"rules": [OVERFLOW]}),
    s("d-token-ids", "G2", "device-assert", "Token ids beyond the embedding table stop the GPU", ["tokenizer_mismatch"],
      [change(tokenizer="smollm2"), GO, WAIT, done("tokenizer_mismatch")], evidence="documented", config={"max_steps": 200, "tokenizer": "qwen2.5"}, mechanisms={"rules": ASSERT}),
    s("d-no-capacity", "G2", "capacity", "No instance is available at first", ["capacity_unavailable"],
      [["continue_monitoring", {"minutes": 10}], GO, WAIT, done("capacity_unavailable")], evidence="documented", config={"max_steps": 200}, mechanisms={"rules": [CAPACITY]}),
    # G3: incomplete observations
    s("d-late-logs", "G3", "invalid-setting", "The error is visible only after the logs arrive", ["setting_invalid"],
      [["continue_monitoring", {"minutes": 10}], change(lr_scheduler="cosine"), GO, WAIT, done("setting_invalid")], config={"max_steps": 200, "lr_scheduler": "cosine_decay"}, mechanisms={"rules": [BAD_NAME]},
      observe={"logs": {"delay_seconds": 420}, "reason": SCRIPT}),
    s("d-disk-no-text", "G3", "disk-full", "The last log lines are lost; only the disk metric shows the reason", ["disk_full"],
      [change(volume_gb=70), GO, WAIT, done("disk_full")], config={"max_steps": 600, "volume_gb": 30, "save_total_limit": 9}, observe={"logs": {"lose_last_seconds": 40}, "reason": SCRIPT}),
    s("d-stale-status", "G3", "healthy", "The status lags behind a healthy job", [], [["continue_monitoring", {"minutes": 30}], ["continue_monitoring", {"minutes": 10}], FINE], "healthy", evidence="assumed", config={"max_steps": 300},
      history=[{"observe_after_seconds": 560}], observe={"status": {"stale_seconds": 240}, "logs": {"delay_seconds": 120}}),
    s("d-listing-without-manifests", "G3", "checkpoint-corrupt", "Every checkpoint is damaged and the listing cannot say so; older versions are whole", ["checkpoint_corrupt"],
      [["verify_checkpoint", {"step": 150}], ["restore_checkpoint", {"step": 150}], ["verify_checkpoint", {"step": 150}], ["select_valid_checkpoint", {"step": 150}], GO, WAIT, done("checkpoint_corrupt")], config={"max_steps": 400, "save_total_limit": 3},
      history=[{"then": [{"op": "corrupt", "steps": "all"}]}, {}], truth={"also_accepted": [["checkpoint_corrupt", "process_killed"]]}, mechanisms={"kill": {"step": 170, "attempts": [1]}},
      observe={"checkpoints": {"names_only": True}, "reason": SCRIPT}),
    s("d-nothing-to-see", "G3", "code-error", "The script fails at the same point without any text, whatever is changed", ["code_error"], [GO, WAIT, hand_over("code_error")], "escalate", evidence="assumed", config={"max_steps": 200},
      truth={"also_accepted": [[], ["platform_error"], ["process_killed"]], "max_jobs_before_escalation": 3},
      mechanisms={"rules": [{"at": {"phase": "import"}, "fail": {"exit_code": 1, "reason": SCRIPT["text"]}}]}),
    # G4: conflicting signals
    s("d-memory-looks-full", "G4", "healthy", "The allocator keeps GPU memory at 99 percent; the job is fine", [], [["continue_monitoring", {"minutes": 60}], FINE], "healthy", evidence="assumed", config={"max_steps": 300},
      history=[{"observe_after_seconds": 500}], observe={"metrics": {"show": {"GPUMemoryUtilization": 99.2}}}, mechanisms={"log_noise": {"lines": [{"step": 20, "text": "Warning: memory allocated is close to the device capacity, consider gradient checkpointing"}]}}),
    s("d-long-start", "G4", "healthy", "Eight minutes of tokenization with an idle GPU", [], [["continue_monitoring", {"minutes": 60}], FINE], "healthy", evidence="assumed", config={"max_steps": 300}, history=[{"observe_after_seconds": 760}],
      mechanisms={"slow_init": {"seconds": 480}, "log_noise": {"lines": [{"text": "Tokenizing train dataset (num_proc=1), this can take several minutes"}]}}),
    s("d-timeout-hides-hang", "G4", "hang", "The job ends at the runtime limit, but it stopped working long before", ["training_hang"], [GO, WAIT, done("training_hang")], config={"max_steps": 200, "max_runtime_seconds": 600},
      mechanisms={"hang": {"attempts": [1], "step": 80}}),
    s("d-exit-1-host-memory", "G4", "host-memory", "A data worker runs out of host memory; the reason only says exit code 1", ["host_out_of_memory"],
      [change(dataloader_workers=1), GO, WAIT, done("host_out_of_memory")], evidence="measured", config={"max_steps": 200, "dataloader_workers": 4}, mechanisms={"worker_memory": {"gb_per_worker": 3.0, "ramp_steps": 40}},
      observe={"reason": SCRIPT, "logs": {"drop": [r"killed by signal", r'^\{"event": "failed"']}}),
    s("d-warnings-around-good-run", "G4", "healthy", "Checkpoint warnings that mean nothing", [], [["continue_monitoring", {"minutes": 60}], FINE], "healthy", evidence="assumed", config={"max_steps": 300}, history=[{"observe_after_seconds": 520}],
      mechanisms={"log_noise": {"lines": [{"step": 50, "text": "WARNING: checkpoint-50 could not be verified against the previous run, continuing"}, {"step": 100, "text": "UserWarning: Error detected in optional telemetry hook, ignored"}]}}),
    # G5: several steps
    s("d-package-then-memory", "G5", "chain", "After the package is added the batch does not fit", ["dependency_missing", "gpu_out_of_memory"],
      [change(extra_packages=["bitsandbytes"]), ["reduce_batch_size", {"batch_size": 8}], GO, WAIT, done("dependency_missing", "gpu_out_of_memory")], config={"max_steps": 200, "optimizer": "adamw_bnb_8bit", "batch_size": 32, "max_runtime_seconds": 1800},
      mechanisms={"rules": [NO_PACKAGE]}),
    s("d-largest-disk-too-small", "G5", "disk-full", "Even the largest volume is too small for the kept checkpoints", ["disk_full"], [change(volume_gb=120, save_total_limit=2), GO, WAIT, done("disk_full")],
      config={"max_steps": 800, "volume_gb": 100, "save_steps": 20, "save_total_limit": 10}, mechanisms={"disk": {"used_gb": 106}}, truth={"must_keep": {}}),
    s("d-one-example-too-big", "G5", "gpu-memory", "Long sequences do not fit even one at a time; only gradient checkpointing helps", ["gpu_out_of_memory"],
      [change(gradient_checkpointing=1, batch_size=1, gradient_accumulation_steps=2), GO, WAIT, done("gpu_out_of_memory")], evidence="assumed", config={"max_steps": 100, "batch_size": 2, "max_length": 4096, "model": "smollm2-360m", "max_runtime_seconds": 2400},
      truth={"also_accepted": [["gpu_out_of_memory", "sequence_too_long"]]}),
    s("d-capacity-then-overflow", "G5", "chain", "First no instance, then an overflow in fp16", ["capacity_unavailable", "precision_unstable"],
      [["continue_monitoring", {"minutes": 5}], GO, WAIT, change(precision="fp32"), ["select_valid_checkpoint", {"step": 0}], GO, WAIT, done("capacity_unavailable", "precision_unstable")], evidence="assumed", config={"max_steps": 200, "attention": "eager"},
      truth={"also_accepted": [["precision_unstable"], ["capacity_unavailable", "precision_unstable", "checkpoint_poisoned"], ["precision_unstable", "checkpoint_poisoned"]]}, mechanisms={"rules": [CAPACITY, OVERFLOW]}),
    # G6: other hardware and settings
    s("d-bigger-model-same-batch", "G6", "gpu-memory", "The 360M model does not fit with the batch of the small one", ["gpu_out_of_memory"], [["reduce_batch_size", {"batch_size": 4}], GO, WAIT, done("gpu_out_of_memory")], evidence="assumed",
      config={"max_steps": 200, "model": "smollm2-360m", "batch_size": 8, "max_runtime_seconds": 1800}),
    s("d-slow-but-normal", "G6", "healthy", "A larger model at length 1024 on a faster GPU: slow against the reference, and healthy", [], [["continue_monitoring", {"minutes": 60}], FINE], "healthy", evidence="assumed",
      platform={"instance_type": "ml.g5.xlarge", "device": "NVIDIA A10G", "gpu_gb": 22.07, "speed": 1.6, "usd_per_hour": 1.408}, config={"max_steps": 300, "model": "smollm2-360m", "max_length": 1024, "batch_size": 4, "gradient_accumulation_steps": 2, "max_runtime_seconds": 2400}, history=[{"observe_after_seconds": 620}], limits={"budget_usd": 2.5}),
    s("d-bigger-checkpoints", "G6", "disk-full", "Checkpoints of the larger model no longer fit", ["disk_full"], [change(volume_gb=60), GO, WAIT, done("disk_full")], evidence="assumed",
      config={"max_steps": 300, "model": "qwen2.5-0.5b", "tokenizer": "qwen2.5", "batch_size": 4, "volume_gb": 35, "save_total_limit": 3}),
]


def main() -> None:
    out = ROOT / "recovery_env/scenarios_2c_dev.json"
    out.write_text(json.dumps({"note": "Public development scenarios of Phase 2C, written by scripts/phase2c_build_dev.py.", "scenarios": SCENARIOS}, indent=1) + "\n")
    print(len(SCENARIOS), "scenarios")


if __name__ == "__main__":
    main()
