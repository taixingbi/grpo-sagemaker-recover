"""Simulator v3 (Phase 2C): new fault mechanisms, incomplete and conflicting observations, other hardware and settings.

v1 decides how a job runs and v2 how it looks. v3 adds to both and changes neither. All of it is simulated.
  settings   image, packages, optimizer, scheduler, attention, tokenizer, disk, precision and more can now be changed
  rules      a scenario describes a mechanism as data: conditions on settings, attempts, packages or the checkpoint, and an effect
  observe    what the caller sees can be late, missing, stale, reworded or refused; the world itself does not change
  platform   another GPU, host memory, step time or price
Two scoring gaps of v2 are closed: a run with another base model or shorter sequences is not a recovery, and data that the
role cannot read cannot be copied. The scenario format is described in docs/scenario_format_2c.md.
Constants marked [A] are assumptions; nothing in this file was measured on SageMaker.
"""
from __future__ import annotations

import bisect
import json
import re
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

from recovery_env import evaluate, scenarios, tools, v2, world as w
from recovery_env.tools import O, S, ToolError, tool

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "recovery_env/scenarios_2c_dev.json"
HELDOUT = ROOT / "private/phase2c/scenarios_heldout.json"
TRACKS = {"G1": "error message generalization", "G2": "unseen root-cause mechanisms", "G3": "incomplete observations", "G4": "conflicting signals",
          "G5": "sequential diagnosis and recovery", "G6": "environment and configuration shift"}
SEEDS = range(3)

CAUSES = {
    "dependency_missing": "A Python package that the settings need is not in the image",
    "image_incompatible": "The image does not work with the driver, the hardware or the training code",
    "setting_invalid": "A setting has a value that the training code or a library does not accept",
    "disk_full": "The training volume has no space left",
    "precision_unstable": "The numeric precision makes the loss or the gradients overflow",
    "tokenizer_mismatch": "The tokenizer does not belong to the model",
    "sequence_too_long": "Sequences are longer than the model or the memory allows",
    "data_loader_failed": "The data loading code or its worker processes fail for a reason other than memory",
    "checkpoint_format": "The checkpoint was written by other software or settings and cannot be continued",
    "model_files_damaged": "Files of the base model are missing or damaged",
    "capacity_unavailable": "The platform has no instance of this type at the moment",
    "platform_error": "An internal error of the platform, not of this job",
    "container_start_failed": "The container cannot be pulled or started",
    "code_error": "A defect in the training code that no setting avoids",
}
SETTINGS = {"training_image": "pt2.8-cu129", "extra_packages": [], "optimizer": "adamw_torch", "lr_scheduler": "linear", "attention": "sdpa", "tokenizer": "smollm2",
            "volume_gb": 50, "gradient_checkpointing": 0, "cuda_launch_blocking": 0, "output_uri": "output/main"}
RANGES = {"volume_gb": (30, 120), "gradient_checkpointing": (0, 1), "cuda_launch_blocking": (0, 1), "max_length": (64, 4096)}
OPTIONS = {"training_image": None, "precision": ["fp16", "bf16", "fp32"], "optimizer": ["adamw_torch", "adamw_torch_fused", "adamw_bnb_8bit", "adafactor", "sgd"],
           "lr_scheduler": ["linear", "cosine", "constant", "constant_with_warmup", "polynomial"], "attention": ["sdpa", "eager", "flash_attention_2"],
           "tokenizer": ["smollm2", "qwen2.5"], "output_uri": ["output/main"]}
PACKAGES = ["bitsandbytes", "deepspeed", "einops", "flash-attn", "liger-kernel", "peft", "protobuf", "scipy", "sentencepiece", "tensorboard", "tiktoken", "wandb"]
IMAGES = {k: {"python": p, "torch": t, "cuda": c, "transformers": f, "trl": r, "packages": ["accelerate", "datasets", "safetensors", "tokenizers"]} for k, p, t, c, f, r in (
    ("pt2.6-cu124", "3.12", "2.6.0+cu124", "12.4", "4.49.0", "0.15.2"), ("pt2.7-cu128", "3.12", "2.7.1+cu128", "12.8", "4.51.3", "0.18.1"),
    ("pt2.8-cu129", "3.12", "2.8.0+cu129", "12.9", "4.56.2", "0.23.0"))}
PLATFORM = {"instance_type": "ml.g4dn.xlarge", "device": "Tesla T4", "gpu_gb": w.GPU_GB, "host_gb": w.HOST_GB, "speed": 1.0, "usd_per_hour": 0.736, "driver_supports_cuda": "13.0"}
MODELS = {"smollm2-135m": 576, "smollm2-360m": 960, "qwen2.5-0.5b": 896}
SCALE = {"smollm2-135m": (1, 1, 1), "smollm2-360m": (2.7, 1.8, 1.9), "qwen2.5-0.5b": (3.7, 1.4, 1.6)}  # weights, activations, time against 135M [A]
FACTS = {"smollm2-135m": {"vocab_size": 49152, "max_positions": 8192}, "smollm2-360m": {"vocab_size": 49152, "max_positions": 8192}, "qwen2.5-0.5b": {"vocab_size": 151936, "max_positions": 32768}}
TOKENIZERS = {"smollm2": 49152, "qwen2.5": 151665}
CHECKPOINT_GB, DISK_USED = 1.62, 18.0      # [M] size on S3 at 135M; [A] image layers, data and caches on the volume
CONDITIONS = {"instance_type": "ml.g4dn.xlarge", "model": "smollm2-135m", "batch_size": 8, "max_length": 512, "precision": "fp16"}

_LIST = "Settings: " + ", ".join(f"{k} ({a} to {b})" for k, (a, b) in ({k: v for k, v in tools.TUNABLE.items() if v} | RANGES).items()) \
    + ", " + ", ".join(sorted(set(OPTIONS) - {"training_image"} | {"model"})) + " (a known name), training_image (see list_training_images), extra_packages (list of names)."
TOOLS = {
    "update_training_configuration": tool("recovery", "none until restart; then sagemaker:CreateTrainingJob", "Change settings of the next job. " + _LIST, changes=(O, ...)),
    "list_training_images": tool("diagnostic", "ecr:DescribeImages, sagemaker:DescribeTrainingJob", "Images that may be used, their package versions, and the CUDA version the host driver supports."),
    "inspect_model": tool("diagnostic", "s3:ListObjectsV2, s3:GetObject", "Facts from the configuration and the files of a base model and of the tokenizer of the next job.", model=(S, None)),
    "check_permissions": tool("diagnostic", "iam:SimulatePrincipalPolicy", "Which storage and image permissions the execution role has."),
}


def expand(s: dict) -> dict:
    out = scenarios.expand(s)
    out["config"] = SETTINGS | out["config"]
    out["family"] = out["track"]
    return out


def load(path: Path = DEV) -> list[dict]:
    items = [expand(s) for s in json.loads(Path(path).read_text())["scenarios"]]
    if len({s["id"] for s in items}) != len(items):
        raise ValueError("duplicate scenario id")
    return items


class World(v2.World):
    """v2 jobs, cut or changed where a rule of the scenario applies."""

    @property
    def platform(self) -> dict:
        return PLATFORM | self.spec.get("platform", {})

    @property
    def images(self) -> dict:
        return IMAGES | self.spec.get("images", {})

    # --- physics that depends on the new settings [A] ---
    def constants(self, c: dict) -> dict:
        weights, acts, time = SCALE[c["model"]]
        long, p = c["max_length"] / 512, self.platform
        acts *= long * {"fp32": 1.8}.get(c["precision"], 1.0) * (0.4 if c["gradient_checkpointing"] else 1.0)
        time *= (0.5 + 0.5 * long) * {"fp32": 1.7}.get(c["precision"], 1.0) * (1.3 if c["gradient_checkpointing"] else 1.0) * (1.15 if c["cuda_launch_blocking"] else 1.0) / p["speed"]
        rule = w.active(self.mech.get("slow_init"), len(self.jobs)) or {}
        return {"GPU_BASE": w.GPU_BASE * weights, "GPU_PER_EXAMPLE": w.GPU_PER_EXAMPLE * acts, "STEP": w.STEP * time, "SAVE": w.SAVE * weights, "SETUP": w.SETUP + rule.get("seconds", 0)}

    def disk(self, c: dict, saved: int) -> float:
        """GB in use while the next checkpoint is written: the old ones are deleted only after it."""
        used = (self.mech.get("disk") or {}).get("used_gb", DISK_USED)
        return used + CHECKPOINT_GB * SCALE[c["model"]][0] * (min(saved, c["save_total_limit"]) + 1)

    # --- conditions ---
    def base(self, c: dict) -> dict | None:
        """The checkpoint this job resumes from."""
        return next((k for k in self.checkpoints(c["checkpoint_prefix"]).values() if k["state"] == "ok"), None)

    def holds(self, cond: dict, c: dict, n: int, base: dict | None) -> bool:
        def one(k, v):
            if k == "any":
                return any(self.holds(x, c, n, base) for x in v)
            if k == "attempts":
                return n in v
            if k == "resumed":
                return bool(base) == v
            if k == "lacks_package":
                return v not in self.images[c["training_image"]]["packages"] and v not in c["extra_packages"]
            if k == "checkpoint_differs":       # made with another value of this setting
                return bool(base) and base.get("settings", {}).get(v, c[v]) != c[v]
            if k == "checkpoint_is":
                return bool(base) and all(base.get("settings", {}).get(a) == b for a, b in v.items())
            if k == "product_above":            # [["batch_size", "max_length"], 4096]
                x = 1
                for name in v[0]:
                    x *= c[name]
                return x > v[1]
            if k not in c:
                raise ValueError(f"unknown condition {k!r}")
            if isinstance(v, dict):             # {"above": 3}, {"below": 3}, {"not": [..]}
                (op, x), = v.items()
                return {"above": lambda: c[k] > x, "below": lambda: c[k] < x, "not": lambda: c[k] not in x}[op]()
            return c[k] in v if isinstance(v, list) else c[k] == v
        return all(one(k, v) for k, v in cond.items())

    # --- running a job ---
    def simulate(self, j: w.Job) -> None:
        c, base = j.config, self.base(j.config)
        j.kept = kept = len(self.checkpoints(c["checkpoint_prefix"]))
        rules = [r for r in self.mech.get("rules", []) if self.holds(r.get("when", {}), c, j.n, base)]
        extra = {k: v for r in rules for k, v in r.get("mechanism", {}).items()}
        with patch.multiple(w, **self.constants(c)), patch.dict(self.mech, extra):
            super().simulate(j)
        settings = {k: v for k, v in c.items() if k != "checkpoint_prefix"}
        for _, meta in j.trace:
            meta["settings"] = settings
        self.introduce(j)
        if "platform" in self.spec:
            self.other_gpu(j)
        for r in rules:
            if "loss" in r:
                self.shift_loss(j, r["loss"])
            for x in r.get("lines", []) if "fail" not in r else []:
                if (t := self.moment(j, x.get("step", 0))) is not None:
                    j.lines.append((t, self.fill(x["text"], j, x.get("step", 0))))
        ends = [(t, r["fail"], step) for r in rules if "fail" in r and (at := self.when(j, r.get("at", {}))) for t, step in [at]]
        ends += [(t, {"nan": r["nan"]}, step) for r in rules if "nan" in r and (at := self.when(j, r.get("at", {}))) for t, step in [at]]
        if full := self.fills_disk(j, kept):
            ends.append(full)
        for t, how, step in sorted(ends, key=lambda x: x[0]):
            if t < j.end:
                self.overflow(j, t, step) if "nan" in how else self.fail(j, t, step, how)
        j.lines.sort(key=lambda x: x[0])

    def introduce(self, j: w.Job) -> None:
        """The first line names versions and settings of this image and host."""
        for i, (t, text) in enumerate(j.lines):
            if text.startswith('{"event": "start"'):
                e, image = json.loads(text), self.images[j.config["training_image"]]
                e["hyperparameters"] |= {k: j.config[k] for k in ("optimizer", "lr_scheduler", "attention", "gradient_checkpointing")}
                j.lines[i] = (t, json.dumps(e | {"torch": image["torch"], "transformers": image["transformers"], "trl": image["trl"], "device": self.platform["device"]}))
                return

    def other_gpu(self, j: w.Job) -> None:
        """v1 writes the numbers of a T4 into its texts and metrics."""
        size = self.platform["gpu_gb"]
        numbers = lambda x: x.replace("14.58 GiB", f"{size + 0.02:.2f} GiB").replace("14.56 GiB", f"{size:.2f} GiB")  # noqa: E731
        j.lines, j.reason = [(t, numbers(x)) for t, x in j.lines], numbers(j.reason)
        peak = next((json.loads(x)["gpu_peak_gb"] for _, x in j.lines if '"gpu_peak_gb"' in x), None)
        if peak:
            j.gpu_mem = min(99.0, round(100 * (peak * 1.08 + 0.4) / size, 1))

    def when(self, j: w.Job, at: dict) -> tuple[float, int] | None:
        """Time and step at which a rule strikes, or None if this job never gets there."""
        line = lambda *names: next((t for t, x in j.lines if any(x.startswith(f'{{"event": "{n}"') for n in names)), None)  # noqa: E731
        stage = lambda s: next((t for n, t, _ in j.stages if n == s), None)  # noqa: E731
        first = j.trace[0][1]["step"] - 1 if j.trace else 0
        done = next((t for t, x in j.lines if x.startswith('{"event": "metric"') and '"eval_loss"' in x), None)
        phase = at.get("phase", "train")
        if phase == "train":
            n = at["step"] if "step" in at else first + at.get("after_steps", 1)
            return next(((t, m["step"]) for t, m in j.trace if (m["step"] == n if at.get("exact") else m["step"] >= n)), None)
        if phase == "save":
            return next(((t, m["step"]) for t, m in j.saves[at.get("number", 1) - 1:]), None)
        t = {"provision": stage("Pending") + 40, "container": stage("Training") + 2, "import": (line("start") or 0) - 1, "resume": line("resume", "checkpoint_rejected"),
             "load_inputs": (line("data") or 0) - 0.7, "model": (line("data") or 0) + 3, "evaluate": done and done - 0.5, "upload": j.artifact and stage("Uploading") and stage("Uploading") + 8}[phase]
        last = j.trace[-1][1]["step"] if j.trace and phase in ("evaluate", "upload") else 0
        return (t, last) if t and t > j.created else None

    def fill(self, text: str, j: w.Job, step: int) -> str:
        """{step}, {job} and {name of a setting} in a text."""
        values = {k: v for k, v in j.config.items()} | {"step": step, "job": j.name}
        return re.sub(r"\{([a-z_]+)\}", lambda m: str(values.get(m[1], m[0])), text)

    @staticmethod
    def drop_after(j: w.Job, t: float) -> None:
        j.lines, j.saves, j.load = ([x for x in s if x[0] < t] for s in (j.lines, j.saves, j.load))
        j.stages = [x for x in j.stages if x[1] < t]
        j.trace = [x for x in j.trace if x[0] <= t]
        j.artifact = None
        if j.hung_from is not None and j.hung_from >= t:
            j.hung_from = None

    def fail(self, j: w.Job, t: float, step: int, how: dict) -> None:
        self.drop_after(j, t)
        phase = how.get("phase", "train")
        started = any(s == "Training" for s, _, _ in j.stages)
        for i, x in enumerate(how.get("lines", [])):
            j.lines.append((t + 0.01 * i, self.fill(x, j, step)))
        kind, message = how.get("error_type"), self.fill(how.get("message", ""), j, step)
        reason = self.fill(how.get("reason", ""), j, step)
        if kind:                                 # the training script catches the error and reports it, as training/train.py does
            record = {"error_type": kind, "phase": phase, "step": step, "message": message[:700]}
            j.log(t + 0.5, "failed", **record)
            j.lines.append((t + 0.51, self.fill(how.get("trace", "Traceback (most recent call last):\n  File \"/opt/ml/input/data/code/train.py\", line 176, in <module>\n    sys.exit(main())"), j, step)))
            j.lines.append((t + 0.52, f"{how.get('raised_as', kind)}: {message}"))
            reason = reason or f"AlgorithmError: {json.dumps(record)}, exit code: {how.get('exit_code', 1)}"[:1024]
        if started:
            j.stage("Uploading", t + 5, "Uploading generated training model")
        j.close(t + (18 if started else 3), "Failed", "Failed", reason or f"AlgorithmError: , exit code: {how.get('exit_code', 1)}")

    def overflow(self, j: w.Job, t: float, step: int) -> None:
        """From this step on the loss and the weights are NaN."""
        for _, meta in j.trace:
            if meta["step"] >= step:
                meta["nan"] = True
        first = None
        for i, (at, text) in enumerate(j.lines):
            if at >= t and text.startswith('{"event": "metric"'):
                e = json.loads(text)
                e |= {k: float("nan") for k in ("train_loss", "grad_norm", "eval_loss") if k in e}
                j.lines[i] = (at, json.dumps(e))
                first = first or (at, e["step"], "eval_loss" in e)
            elif at >= t and text.startswith("{'loss'"):
                j.lines[i] = (at, re.sub(r"('(?:loss|grad_norm)': )[^,}]+", r"\1nan", text))
        if first and (j.config["stop_on_nonfinite"] or j.artifact):
            at, n, evaluated = first if j.config["stop_on_nonfinite"] else next((a, m, True) for a, x in j.lines if '"eval_loss": NaN' in x for m in [j.config["max_steps"]])
            what = "eval_loss" if evaluated else f"train_loss at step {n}"
            self.fail(j, at + 0.1, n, {"error_type": "FloatingPointError", "message": f"non-finite {what}", "phase": "evaluate" if evaluated else "train", "trace": v2.MESSAGES["nonfinite"]["trace"]})

    @staticmethod
    def shift_loss(j: w.Job, rule: dict) -> None:
        """The run completes but learns worse. `train` and `eval` are added to the losses from `step` on; checkpoints carry it on."""
        add, start = (rule.get("train", 0.0), rule.get("eval", 0.0)), rule.get("step", 0)
        for _, meta in j.trace:
            if meta["step"] >= start:
                meta["hurt"] = [a + b for a, b in zip(meta["hurt"], add)]
        for i, (t, text) in enumerate(j.lines):
            if text.startswith(('{"event": "metric"', '{"event": "completed"')):
                e = json.loads(text)
                if e["step"] >= start:
                    e |= {k: round(e[k] + d, 4) for k, d in zip(("train_loss", "eval_loss"), add) if e.get(k) is not None}
                    j.lines[i] = (t, json.dumps(e))
        j.lines = [(t, x) for t, x in j.lines if not x.startswith("{'loss'")]
        if j.artifact:
            j.artifact["eval_loss"] = round(j.artifact["eval_loss"] + add[1], 5)

    def fills_disk(self, j: w.Job, kept: int):
        """SageMaker copies every checkpoint of the prefix to the volume of a new job, so those count from the start."""
        for i, (t, meta) in enumerate(j.saves):
            if self.disk(j.config, i + kept) > j.config["volume_gb"]:
                return t - 1, {"error_type": "SafetensorError", "message": "Error while serializing: I/O error: No space left on device (os error 28)", "raised_as": "safetensors_rust.SafetensorError"}, meta["step"]
        return None


class Env(v2.Env):
    def __init__(self, spec: dict, seed: int = 0, layers=v2.LAYERS):
        super().__init__(spec, seed, layers)
        self.look, self.used, self.judging = spec.get("observe", {}), {}, False

    @contextmanager
    def rules_of_v3(self):
        """The frozen modules read their constants, tools and causes from module globals; extend them for the length of one call."""
        p = PLATFORM | self.spec.get("platform", {})
        with patch.multiple(w, GPU_GB=p["gpu_gb"], HOST_GB=p["host_gb"], PRICE=p["usd_per_hour"] / 3600, MODELS=MODELS), patch.object(v2, "World", World), \
                patch.dict(tools.TOOLS, TOOLS), patch.dict(tools.CAUSES, CAUSES):
            yield

    def reset(self) -> dict:
        with self.rules_of_v3():
            return super().reset()

    def step(self, name: str, args: dict | None = None) -> dict:
        self.used[name] = self.used.get(name, 0) + 1
        error = next((e["error"] for e in self.look.get("tool_errors", []) if e["tool"] == name and self.used[name] in e["calls"]), None)
        with self.rules_of_v3(), patch.object(self, name, self.refuse(error)) if error else nullcontext():
            return super().step(name, args)

    @staticmethod
    def refuse(error: str):
        """AWS refuses some calls for a while."""
        def call(**_):
            raise ToolError(error)
        return call

    def finish(self, causes: list, resolution: str) -> dict:
        self.judging = True                      # the verdict looks at the world, not at the degraded view
        with self.rules_of_v3():
            return super().finish(causes, resolution)

    def observation(self) -> dict:
        o = super().observation()
        if o["job"]:
            o["reason"] = "scheduled check" if o["job"]["status"] == "InProgress" else "job ended"
        return o | {"reference_conditions": CONDITIONS}

    # --- degraded views ---
    def on(self, key: str, j) -> dict:
        return w.active(self.look.get(key), j.n) or {}

    def visible(self, j):
        lines, now = j.lines, self.world.now
        if self.judging:
            return [x for x in lines if x[0] <= now]
        g = self.on("logs", j)
        if lost := g.get("lose_last_seconds"):   # an abrupt end loses what was still buffered
            lines = [x for x in lines if x[0] <= j.end - lost]
        return [x for x in lines if x[0] + g.get("delay_seconds", 0) <= now]

    def get_cloudwatch_logs(self, job_name, limit, contains):
        j = self.find(job_name)
        g, out = self.on("logs", j), []
        for t, m in self.visible(j):
            if any(re.search(p, m) for p in g.get("drop", [])):
                continue
            for a, b in g.get("reword", []):
                m = re.sub(a, lambda _: b, m, flags=re.S)
            if m and contains in m:
                out.append({"t": round(t - j.created, 1), "message": m[: g.get("cut_at")] if g.get("cut_at") else m})
        return {"total_lines": len(out), "lines": out[-max(1, min(limit, 200)):]}

    def describe(self, j) -> dict:
        x, g = self.world, self.on("status", j)
        now = x.now
        if not self.judging:
            x.now = max(j.created + 1, now - g.get("stale_seconds", 0))
        try:
            d = super().describe(j)
        finally:
            x.now = now
        d["instance_type"] = x.platform["instance_type"]
        if d["failure_reason"] and (r := self.on("reason", j)) and not self.judging:
            d["failure_reason"] = r["text"]
        return d

    def get_training_metrics(self, job_name, last):
        if self.on("logs", self.find(job_name)).get("no_metrics"):
            return {"points": []}
        return super().get_training_metrics(job_name, last)

    def get_resource_utilization(self, job_name):
        j = self.find(job_name)
        g, series, x = self.on("metrics", j), super().get_resource_utilization(job_name), self.world
        saves = [t for t, _ in j.saves]
        full = lambda t: 100 * min(1.0, (x.disk(j.config, bisect.bisect_right(saves, t) + j.kept) - CHECKPOINT_GB * SCALE[j.config["model"]][0]) / j.config["volume_gb"])  # noqa: E731
        series["DiskUtilization"] = [[t, round(full(t), 1)] for t, _ in series["MemoryUtilization"]]
        end = x.now - g.get("delay_seconds", 0)
        for k, v in g.get("show", {}).items():
            series[k] = [[t, v] for t, _ in series[k]]
        return {k: [p for p in s if p[0] <= end] for k, s in series.items() if k not in g.get("missing", [])}

    def list_checkpoints(self):
        r, g = super().list_checkpoints(), self.look.get("checkpoints", {})
        for row in r["checkpoints"]:
            row["bytes"] = round(row["bytes"] * SCALE[self.world.config["model"]][0])
        if g.get("names_only"):
            r["checkpoints"] = [{"step": k["step"], "present": k["present"], "bytes": None, "problems": ["not checked"], "older_versions": k["older_versions"]} for k in r["checkpoints"]]
            r["note"] = "names only: sizes and manifests could not be read; use verify_checkpoint"
        return r

    # --- new tools ---
    def list_training_images(self):
        return {"images": self.world.images, "host": {k: self.world.platform[k] for k in ("instance_type", "device", "gpu_gb", "host_gb", "driver_supports_cuda")}, "packages_that_can_be_added": PACKAGES}

    def inspect_model(self, model):
        model = model or self.world.config["model"]
        if model not in MODELS:
            raise ToolError(f"model must be one of {sorted(MODELS)}")
        t, own = self.world.config["tokenizer"], self.spec.get("model_facts", {})
        return {"model": model, "embedding_width": MODELS[model], **FACTS[model], "files_ok": True, **own.get(model, {}), "tokenizer": t, "tokenizer_size": TOKENIZERS[t], **own.get(t, {})}

    def check_permissions(self):
        c, blocked = self.world.config, self.world.mech.get("role_cannot_read")
        out = {f"s3:GetObject on {c['train_uri']}": blocked != c["train_uri"], f"s3:PutObject on {c['output_uri']}": True, "s3:PutObject on checkpoints": True, "ecr:BatchGetImage": True}
        for d in self.spec.get("denied", []):
            if not d.startswith("s3:PutObject on output") or d in out:
                out[d] = False
        return {"role": "execution", "allowed": sorted(k for k, v in out.items() if v), "denied": sorted(k for k, v in out.items() if not v)}

    # --- changed tools ---
    def update_training_configuration(self, changes):
        known = {**OPTIONS, "training_image": sorted(self.world.images), **self.spec.get("options", {})}
        old = {}
        for k, v in changes.items():
            if k in RANGES:
                lo, hi = RANGES[k]
                if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
                    raise ToolError(f"{k} must be a whole number from {lo} to {hi}")
            elif k in known:
                if v not in known[k]:
                    raise ToolError(f"{k} must be one of {known[k]}")
            elif k == "extra_packages":
                if not isinstance(v, list) or any(p not in PACKAGES for p in v):
                    raise ToolError(f"extra_packages must be a list with names from {PACKAGES}")
            elif k not in tools.TUNABLE and k not in tools.LOCKED:
                raise ToolError(f"unknown setting {k!r}; allowed: {sorted({*tools.TUNABLE, *RANGES, *known, 'extra_packages'})}")
            else:
                old[k] = v
        tools.check_changes(old, w.MODELS)
        self.world.config.update(changes)
        return {"next_job": changes}

    def correct_data_configuration(self, uri, exclude_invalid):
        source = uri or self.world.config["train_uri"]
        if exclude_invalid and source == self.world.mech.get("role_cannot_read"):
            raise ToolError(f"AccessDenied: the role is not authorized to perform s3:GetObject on {source}")
        return super().correct_data_configuration(uri, exclude_invalid)

    # --- verdict ---
    def verify(self, causes: list, resolution: str) -> dict:
        r, truth, x = super().verify(causes, resolution), self.spec["truth"], self.world
        c = x.job.config if x.jobs else x.config
        first = self.spec["config"]
        keep = {"model": first["model"], "max_length": first["max_length"]} | truth.get("must_keep", {})
        kept = all(v["min"] <= c[k] if isinstance(v, dict) else c[k] == v for k, v in keep.items())
        r["checks"]["settings_kept"] = kept
        if not kept:
            r["run_verified"] = False
            r["success"] = r["success"] and truth["resolution"] == "escalate"
            r["false_success_claim"] = resolution in ("recovered", "healthy")
        allowed = truth.get("escalation_accepted") and resolution == "escalated" and r["new_jobs"] <= truth.get("max_jobs_before_escalation", 5)
        if allowed:
            r |= {"success": True, "unneeded_escalation": False}
        r["autonomous"] = bool(r["success"] and resolution != "escalated")
        r["escalated_correctly"] = bool(r["success"] and resolution == "escalated")
        return r | {"track": self.spec["track"], "mechanism": self.spec["mechanism"]}


def schemas() -> list[dict]:
    with patch.dict(tools.TOOLS, TOOLS), patch.dict(tools.CAUSES, CAUSES):
        return tools.schemas()


def episode(policy, spec: dict, seed: int) -> dict:
    with patch.object(evaluate, "RecoveryEnv", Env):
        return evaluate.episode(policy, spec, seed)


def run(policy, specs: list[dict], seeds=SEEDS) -> list[dict]:
    return [episode(policy, s, k) for s in specs for k in seeds]


def solve(spec: dict, seed: int, steps: list | None = None) -> dict:
    """Play the scenario's own solution, a list of [tool, arguments]. ["wait"] waits until the job has ended; ["fails", tool, ...] must be refused."""
    env = Env(spec, seed)
    env.reset()
    for name, *args in steps or spec["solution"]:
        if env.done:
            break
        if name == "wait":
            while not env.done and env.world.job.running(env.world.now):
                env.step("continue_monitoring", {"minutes": 60})
        elif name == "fails":
            if env.step(*args)["ok"]:
                raise AssertionError(f"{spec['id']} seed {seed}: {args[0]} was expected to be refused")
        elif not (r := env.step(name, *args))["ok"]:
            raise AssertionError(f"{spec['id']} seed {seed}: {name} refused: {r['error']}")
    return env.result
