"""Single-GPU SFT entry point for a SageMaker training job (also runs locally on CPU).

Reads   /opt/ml/input/data/{model,train}, /opt/ml/input/config/hyperparameters.json
Writes  /opt/ml/checkpoints, /opt/ml/model, /opt/ml/output/failure
Set ML_ROOT to use another directory in place of /opt/ml.

Every log line meant for machines is one JSON object with an "event" key.
"""
from __future__ import annotations

import json
import math
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpointing  # noqa: E402

ROOT = Path(os.environ.get("ML_ROOT", "/opt/ml"))
CHECKPOINTS = ROOT / "checkpoints"
EXIT_SIGTERM = 143

DEFAULTS = {
    "max_steps": 200, "batch_size": 8, "max_length": 512, "learning_rate": 5e-5, "warmup_steps": 10,
    "logging_steps": 10, "save_steps": 50, "save_total_limit": 2, "seed": 42, "precision": "fp16",
    # Added in Phase 2B. The defaults keep the earlier behavior.
    "gradient_accumulation_steps": 1, "dataloader_workers": 0, "max_grad_norm": 1.0, "stop_on_nonfinite": 1,
}
PRECISIONS = ("fp16", "bf16", "fp32")
state = {"step": 0, "phase": "startup"}


class CheckpointError(RuntimeError):
    """Checkpoints exist but none can be trusted."""


def emit(event: str, **fields) -> None:
    print(json.dumps({"event": event, "time": round(time.time(), 3), **fields}), flush=True)


def load_hyperparameters(path: Path) -> dict:
    """SageMaker passes every hyperparameter as a string; restore types and reject bad values."""
    raw = json.loads(path.read_text()) if path.exists() else {}
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown hyperparameters: {sorted(unknown)}")
    hp = {k: type(d)(raw.get(k, d)) for k, d in DEFAULTS.items()}
    for k in ("max_steps", "batch_size", "max_length", "logging_steps", "save_steps", "save_total_limit", "gradient_accumulation_steps"):
        if hp[k] < 1:
            raise ValueError(f"{k} must be at least 1, got {hp[k]}")
    if hp["dataloader_workers"] < 0 or hp["max_grad_norm"] < 0 or hp["stop_on_nonfinite"] not in (0, 1):
        raise ValueError("dataloader_workers and max_grad_norm must not be negative; stop_on_nonfinite must be 0 or 1")
    if not (math.isfinite(hp["learning_rate"]) and hp["learning_rate"] > 0):
        raise ValueError(f"learning_rate must be positive and finite, got {hp['learning_rate']}")
    if hp["precision"] not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {hp['precision']!r}")
    return hp


def write_failure(exc: BaseException) -> None:
    """SageMaker returns the first 1,024 characters of this file as FailureReason."""
    out = ROOT / "output"
    out.mkdir(parents=True, exist_ok=True)
    record = {"error_type": type(exc).__name__, "phase": state["phase"], "step": state["step"], "message": str(exc)[:700]}
    (out / "failure").write_text(json.dumps(record)[:1024])


def run() -> int:
    hp = load_hyperparameters(ROOT / "input/config/hyperparameters.json")
    state["phase"] = "import"
    import torch
    import transformers
    import trl
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    cuda = torch.cuda.is_available()
    precision = hp["precision"] if cuda else "fp32"
    emit("start", hyperparameters=hp, precision_used=precision, torch=torch.__version__,
         transformers=transformers.__version__, trl=trl.__version__, device=torch.cuda.get_device_name(0) if cuda else "cpu")

    state["phase"] = "resume_check"
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    resume, rejected = checkpointing.latest_valid(CHECKPOINTS)
    for name, problems in rejected.items():
        emit("checkpoint_rejected", checkpoint=name, problems=problems)
    if resume is None and rejected:
        # Restarting from step 0 would silently discard progress, so make it an explicit failure.
        raise CheckpointError(f"no valid checkpoint among {sorted(rejected)}")
    emit("resume" if resume else "fresh_start", checkpoint=resume.name if resume else None)

    state["phase"] = "load_inputs"
    model_dir, data_dir = ROOT / "input/data/model", ROOT / "input/data/train"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    data = load_dataset("json", data_files={s: str(data_dir / f"{s}.jsonl") for s in ("train", "eval")},
                        cache_dir=os.environ.get("HF_DATASETS_CACHE", "/tmp/hf_datasets"))
    # A prompt that fills max_length leaves no completion token to learn from. A batch made only of
    # such examples has an undefined (NaN) loss, so drop them.
    before = {k: len(v) for k, v in data.items()}
    data = data.filter(lambda e: len(tokenizer(e["prompt"])["input_ids"]) < hp["max_length"])
    emit("data", **{k: len(v) for k, v in data.items()}, dropped={k: before[k] - len(v) for k, v in data.items()})

    stop = {"signal": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(signal=True))

    class Callback(TrainerCallback):
        def on_step_end(self, args, st, control, **_):
            state["step"] = st.global_step
            if stop["signal"]:  # SageMaker allows 120 s between SIGTERM and SIGKILL
                control.should_save = control.should_training_stop = True
            return control

        def on_log(self, args, st, control, logs=None, **_):
            names = {"loss": "train_loss", "eval_loss": "eval_loss", "grad_norm": "grad_norm", "learning_rate": "learning_rate"}
            m = {new: float(logs[old]) for old, new in names.items() if old in (logs or {})}
            if m:
                if cuda:
                    m["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
                emit("metric", step=st.global_step, **m)
            if hp["stop_on_nonfinite"] and not math.isfinite(m.get("train_loss", 0.0)):
                raise FloatingPointError(f"non-finite train_loss at step {st.global_step}")

        def on_save(self, args, st, control, **_):
            path = CHECKPOINTS / f"checkpoint-{st.global_step}"
            manifest = checkpointing.write_manifest(path, step=st.global_step)
            emit("checkpoint_saved", step=st.global_step, bytes=sum(f["size"] for f in manifest["files"].values()))

    args = SFTConfig(
        output_dir=str(CHECKPOINTS), max_steps=hp["max_steps"], per_device_train_batch_size=hp["batch_size"],
        per_device_eval_batch_size=hp["batch_size"], max_length=hp["max_length"], learning_rate=hp["learning_rate"],
        warmup_steps=hp["warmup_steps"], logging_steps=hp["logging_steps"], logging_nan_inf_filter=False,
        save_strategy="steps", save_steps=hp["save_steps"], save_total_limit=hp["save_total_limit"],
        seed=hp["seed"], data_seed=hp["seed"], fp16=precision == "fp16", bf16=precision == "bf16", use_cpu=not cuda,
        gradient_accumulation_steps=hp["gradient_accumulation_steps"], dataloader_num_workers=hp["dataloader_workers"],
        max_grad_norm=hp["max_grad_norm"], gradient_checkpointing=False, dataloader_pin_memory=cuda, report_to="none", disable_tqdm=True,
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=data["train"], eval_dataset=data["eval"],
                         processing_class=tokenizer, callbacks=[Callback()])

    state["phase"] = "train"
    began = time.time()
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if stop["signal"]:
        emit("stopped_by_sigterm", step=state["step"])
        return EXIT_SIGTERM

    state["phase"] = "evaluate"
    eval_loss = trainer.evaluate()["eval_loss"]
    if not math.isfinite(eval_loss):
        raise FloatingPointError("non-finite eval_loss")

    state["phase"] = "save_model"
    out = ROOT / "model"
    trainer.save_model(str(out))
    checkpointing.write_manifest(out, step=trainer.state.global_step, eval_loss=eval_loss)
    emit("completed", step=trainer.state.global_step, eval_loss=eval_loss, train_seconds=round(time.time() - began, 1),
         resumed_from=resume.name if resume else None)
    return 0


def main() -> int:
    try:
        return run()
    except Exception as e:
        write_failure(e)
        emit("failed", error_type=type(e).__name__, phase=state["phase"], step=state["step"], message=str(e)[:700])
        raise


if __name__ == "__main__":
    sys.exit(main())
