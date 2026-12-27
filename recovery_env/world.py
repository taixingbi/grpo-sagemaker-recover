"""A small causal model of one training project on SageMaker: settings, storage, faults and jobs.

A job's logs, metrics, status and checkpoints follow from its settings and the active mechanisms. Nothing maps
an action to a stored answer. Constants are marked:
  [M] measured on SageMaker (Phase 1 or 2A)   [L] measured locally   [A] assumption, not validated
"""
from __future__ import annotations

import bisect
import copy
import json
import math
import random

# --- timing, seconds ---
PENDING, DOWNLOAD = (45, 125), (267, 297)  # [M] typical range; the longest pending time seen was 296
START, SETUP = 10.0, 4.7                   # [M] container start to first event; first event to first step
STEP, SAVE, EVAL, UPLOAD = 0.38, 7.2, 2.0, 22.0  # [M] at batch 8
STOP_DELAY, SIGTERM_GRACE = 121.0, 120.0   # [M] limit reached to stop; [M/AWS docs] SIGTERM to SIGKILL
# --- memory ---
GPU_GB, GPU_BASE, GPU_PER_EXAMPLE = 14.56, 1.6, 0.857  # [M] capacity and 8.46 GB at batch 8; [A] linear in batch size
HOST_GB, HOST_BASE = 16.0, 5.9             # [M] 36.7% in healthy jobs
WORKER_GB = 0.35                           # [A] normal data-loading worker
HOST_KILL = 0.96                           # [A] share of host memory at which the kernel kills the process
# --- learning ---
LR0 = 5e-5
TRAIN_CURVE = [(0, 2.40), (10, 2.30), (50, 2.22), (100, 2.12), (200, 2.10), (250, 1.98), (300, 1.82), (400, 1.76), (500, 1.70), (550, 1.60), (600, 1.42), (800, 1.48), (3000, 1.05)]  # [M] to step 800
EVAL_CURVE = [(0, 2.19), (50, 2.10), (200, 2.0565), (800, 2.148), (3000, 2.45)]  # [M] at 200 and 800; [A] elsewhere
LR_NO_LEARNING, LR_DAMAGE = 0.05, 40.0     # ratios to LR0. [L] 0.01 barely learns, 100 diverges; [A] the limits between
LR_NAN = 4000.0                            # [A] NaN in fp16. On CPU in fp32 no rate up to 10 gave NaN, only huge losses [L]
# Change of (train loss, eval loss) once fully affected [L], and the share reached per step [A]
DIVERGED, SHUFFLED, EMPTY = ((5.2, 5.1), 0.04), ((0.6, 0.23), 0.02), ((None, 1.45), 0.1)
HEALING = 0.9995                           # [A] damage left after one healthy step
NOISE = 0.09                               # [M] spread of logged train loss

CLOUDWATCH_PERIOD = 60                     # [M]
PRICE = 0.736 / 3600
MODELS = {"smollm2-135m": 576, "smollm2-360m": 960}


def curve(points, x):
    i = max(1, min(len(points) - 1, bisect.bisect_left([p[0] for p in points], x)))
    (x0, y0), (x1, y1) = points[i - 1], points[i]
    return y0 + (y1 - y0) * min(1.0, max(0.0, (x - x0) / (x1 - x0)))


def active(rule: dict | None, n: int) -> dict | None:
    """Faults may be limited to some attempts, for example [1] for a transient one."""
    return rule if rule and (rule.get("attempts") in (None, "all") or n in rule["attempts"]) else None


class Job:
    def __init__(self, name: str, n: int, config: dict, created: float):
        self.name, self.n, self.config, self.created = name, n, copy.deepcopy(config), created
        self.lines: list[tuple[float, str]] = []
        self.stages: list[tuple[str, float, str]] = []
        self.saves: list[tuple[float, dict]] = []
        self.load: list[tuple[float, float, float, float]] = []  # from time: gpu %, cpu %, host GB
        self.gpu_mem = 0.0
        self.end, self.status, self.secondary, self.reason, self.artifact = math.inf, "InProgress", "", "", None
        self.committed = 0

    def log(self, t: float, event: str, **fields) -> None:
        self.lines.append((t, json.dumps({"event": event, "time": round(t, 3), **fields})))

    def stage(self, name: str, t: float, message: str) -> None:
        self.stages.append((name, t, message))

    def close(self, t: float, status: str, secondary: str, reason: str = "") -> None:
        self.end, self.status, self.secondary, self.reason = t, status, secondary, reason
        self.stage(secondary, t, {"Completed": "Training job completed", "Failed": "Training job failed", "Stopped": "Training job stopped",
                                  "MaxRuntimeExceeded": "Training job runtime exceeded MaxRuntimeInSeconds provided"}[secondary])

    @property
    def started(self) -> float:
        return next((t for s, t, _ in self.stages if s == "Downloading"), math.inf)

    def running(self, now: float) -> bool:
        return now < self.end

    def billed(self, now: float) -> float:
        return max(0.0, min(now, self.end) - self.started)

    def metric_series(self, now: float) -> dict[str, list]:
        out = {k: [] for k in ("CPUUtilization", "MemoryUtilization", "GPUUtilization", "GPUMemoryUtilization")}
        t, starts = self.started + 45, [x[0] for x in self.load]
        rng = random.Random(self.name)
        while t <= min(now, self.end):
            i = bisect.bisect_right(starts, t) - 1
            gpu, cpu, host = self.load[i][1:] if i >= 0 else (0.0, 3.0, 0.6)
            values = (cpu + rng.uniform(-2, 2) if cpu > 5 else cpu, 100 * host / HOST_GB, gpu + rng.uniform(-2, 2) if gpu > 5 else gpu, self.gpu_mem if gpu or cpu > 5 or i >= 0 else 0.0)
            for k, v in zip(out, values):
                out[k].append([round(t, 1), round(min(100.0, max(0.0, v)), 1)])
            t += CLOUDWATCH_PERIOD
        return out


class World:
    """Everything that exists outside the agent, including what it must not see."""

    def __init__(self, spec: dict, seed: int):
        self.spec, self.seed, self.rng = spec, seed, random.Random(f"{spec['id']}:{seed}")
        self.now, self.jobs = 0.0, []
        self.tag = f"{self.rng.getrandbits(40):010x}"
        self.mech = {k: self.draw(v) for k, v in spec.get("mechanisms", {}).items()}
        self.datasets = {k: self.draw(v) for k, v in spec["datasets"].items()}
        self.prefixes: dict[str, dict[int, list]] = {"run": {}}  # checkpoint prefix -> step -> object versions
        self.config = self.draw(spec["config"]) | {"checkpoint_prefix": "run"}

    def draw(self, v):
        """{"range": [a, b]} in a scenario becomes one number per seed."""
        if isinstance(v, dict):
            if set(v) == {"range"}:
                a, b = v["range"]
                return self.rng.randint(a, b) if isinstance(a, int) and isinstance(b, int) else round(self.rng.uniform(a, b), 4)
            return {k: self.draw(x) for k, x in v.items()}
        return [self.draw(x) for x in v] if isinstance(v, list) else copy.deepcopy(v)

    # --- time and storage ---
    @property
    def job(self) -> Job:
        return self.jobs[-1]

    def advance(self, seconds: float) -> None:
        self.now += seconds
        self.commit()

    def commit(self) -> None:
        """Checkpoints reach S3 only up to the present moment."""
        for j in self.jobs:
            while j.committed < len(j.saves) and j.saves[j.committed][0] <= self.now:
                store = self.prefixes[j.config["checkpoint_prefix"]]
                saved = j.saves[j.committed][1]
                store.setdefault(saved["step"], []).append(dict(saved))
                for step in sorted((s for s, v in store.items() if v[-1]), reverse=True)[j.config["save_total_limit"]:]:
                    store[step].append(None)  # deletion is mirrored to S3; the old version stays
                j.committed += 1

    def checkpoints(self, prefix: str | None = None) -> dict[int, dict]:
        return {s: v[-1] for s, v in sorted(self.prefixes[prefix or self.config["checkpoint_prefix"]].items(), reverse=True) if v[-1]}

    def tamper(self, op: str, steps="all") -> None:
        store = self.prefixes[self.config["checkpoint_prefix"]]
        now = list(self.checkpoints())
        for s in now[:1] if steps == "latest" else now if steps == "all" else [x for x in steps if x in now]:
            if op in ("corrupt", "partial"):
                store[s].append({**store[s][-1], "state": op})
            elif op == "delete":
                store[s].append(None)
            elif op == "purge":  # only the newest version is left
                store[s] = store[s][-1:]
        if op == "purge_old":
            for s in list(store):
                if store[s][-1] is None:
                    del store[s]

    # --- jobs ---
    def submit(self) -> Job:
        n = len(self.jobs) + 1
        j = Job(f"train-{self.tag}-a{n}", n, self.config, self.now)
        self.jobs.append(j)
        self.simulate(j)
        self.commit()
        return j

    def stop(self) -> None:
        """StopTrainingJob: SIGTERM, a final checkpoint if the process still responds, then the end."""
        j = self.job
        training = next((t for s, t, _ in j.stages if s == "Training"), math.inf)
        responsive = not (j.hung_from is not None and self.now >= j.hung_from)
        self.cut(j, self.now, "Stopped", graceful=responsive and self.now > training + START + SETUP)

    def cut(self, j: Job, t: float, secondary: str, graceful: bool) -> None:
        j.lines = [x for x in j.lines if x[0] <= t]
        j.saves = [x for x in j.saves if x[0] <= t]
        j.stages = [x for x in j.stages if x[1] <= t]
        j.load = [x for x in j.load if x[0] <= t]
        end = t + (30 if graceful else SIGTERM_GRACE + 10)
        if any(s == "Training" for s, _, _ in j.stages):
            j.stage("Stopping", t, "Stopping the training job")
            if graceful:
                at = max((s for s in j.trace if s[0] <= t), default=None)
                if at and at[1]["step"]:
                    j.saves.append((t + 10, at[1]))
                    j.log(t + 10, "checkpoint_saved", step=at[1]["step"], bytes=1_619_270_000)
                    j.log(t + 10, "stopped_by_sigterm", step=at[1]["step"])
        j.close(end, "Stopped", secondary)

    def simulate(self, j: Job) -> None:
        c, m, n = j.config, self.mech, j.n
        rng = random.Random(f"{self.spec['id']}:{self.seed}:{n}")
        j.hung_from, j.trace = None, []
        on = lambda k: active(m.get(k), n)  # noqa: E731
        t = self.now
        j.stage("Starting", t, "Starting the training job")
        j.stage("Pending", t + 0.3, "Preparing the instances for training")
        t += (on("slow_start") or {}).get("seconds") or rng.uniform(*PENDING)
        j.stage("Downloading", t, "Downloading the training image")
        t += rng.uniform(*DOWNLOAD)
        training = t
        j.stage("Training", t, "Training image download completed. Training in progress.")
        limit = training + c["max_runtime_seconds"] + STOP_DELAY
        hp = {k: c[k] for k in ("max_steps", "batch_size", "max_length", "learning_rate", "warmup_steps", "logging_steps", "save_steps", "save_total_limit", "seed",
                                "precision", "gradient_accumulation_steps", "dataloader_workers", "max_grad_norm", "stop_on_nonfinite")}
        t += START
        j.log(t, "start", hyperparameters=hp, precision_used=c["precision"], torch="2.8.0+cu129", transformers="4.56.2", trl="0.23.0", device="Tesla T4")
        host = HOST_BASE + c["dataloader_workers"] * WORKER_GB
        j.load.append((t, 0.0, 99.0, 1.5))

        def fail(t: float, phase: str, step: int, kind: str, message: str) -> None:
            record = json.dumps({"error_type": kind, "phase": phase, "step": step, "message": message[:700]})
            j.log(t, "failed", error_type=kind, phase=phase, step=step, message=message[:700])
            j.stage("Uploading", t + 5, "Uploading generated training model")
            j.close(t + 18, "Failed", "Failed", f"AlgorithmError: {record}, exit code: 1"[:1024])

        def killed(t: float) -> None:
            j.stage("Uploading", t + 5, "Uploading generated training model")
            j.close(t + 18, "Failed", "Failed", "AlgorithmError: , exit code: 137")

        # --- resume, as training/checkpointing.latest_valid does it ---
        found, t = self.checkpoints(c["checkpoint_prefix"]), t + 5
        base = None
        rejected = []
        for step, ck in found.items():
            bad = {"corrupt": "hash mismatch: model.safetensors", "partial": "manifest missing (incomplete save or upload)"}.get(ck["state"])
            if not bad:
                base = ck
                break
            rejected.append(f"checkpoint-{step}")
            j.log(t, "checkpoint_rejected", checkpoint=f"checkpoint-{step}", problems=[bad])
        if rejected and not base:
            return fail(t, "resume_check", 0, "CheckpointError", f"no valid checkpoint among {sorted(rejected)}")
        j.log(t, "resume" if base else "fresh_start", checkpoint=f"checkpoint-{base['step']}" if base else None)
        data = self.datasets[c["train_uri"]]
        errors = {"invalid_json": ("DatasetGenerationError", "An error occurred while generating the dataset"),  # [L] texts
                  "null_prompt": ("ValueError", "You need to specify either `text` or `text_target`."),
                  "null_completion": ("AttributeError", "'NoneType' object has no attribute 'endswith'")}
        if data["state"] in errors:
            return fail(t + 1, "load_inputs", 0, *errors[data["state"]])
        rows = data.get("rows", 2000)
        j.log(t + 1.2, "data", train=int(rows * 0.968), eval=92, dropped={"train": rows - int(rows * 0.968), "eval": 8})
        t += SETUP
        if base and base["model"] != c["model"]:
            a, b = MODELS[base["model"]], MODELS[c["model"]]
            return fail(t, "train", 0, "RuntimeError", "Error(s) in loading state_dict for LlamaForCausalLM:\n\tsize mismatch for model.embed_tokens.weight: "
                        f"copying a param with shape torch.Size([49152, {a}]) from checkpoint, the shape in current model is torch.Size([49152, {b}]).")

        # --- training loop ---
        b, acc, w = c["batch_size"], c["gradient_accumulation_steps"], c["dataloader_workers"]
        peak = GPU_BASE + GPU_PER_EXAMPLE * b
        if peak > GPU_GB:
            tried = 18 if b % 2 else 20
            return fail(t + 1, "train", base["step"] if base else 0, "OutOfMemoryError", f"CUDA out of memory. Tried to allocate {tried}.00 MiB. GPU 0 has a total capacity of 14.58 GiB of which 15.44 MiB is free. "
                        "Including non-PyTorch memory, this process has 14.56 GiB memory in use.")
        j.gpu_mem = min(99.0, 92.4 * max(1.0, peak / 13.5)) if peak > 7 else 60.0
        s0 = base["step"] if base else 0
        good, hurt, nan = (base["good"], list(base["hurt"]), base["nan"]) if base else (0, [0.0, 0.0], False)
        ratio = c["learning_rate"] / LR0
        compute = STEP * b / 8 * acc * (on("slow_compute") or {}).get("factor", 1.0)
        io, hang, leak, kill = on("slow_loading"), on("hang"), on("host_leak"), on("kill")
        usage, last = host, None
        for step in range(s0 + 1, c["max_steps"] + 1):
            began = t
            if hang and step >= hang["step"] and (w > 0 or not hang.get("only_with_workers")) and step - s0 > hang.get("after", 0):
                j.hung_from = t
                j.load.append((t, 0.0, 4.0, usage))
                break
            wait = 0.0
            if io and io.get("from_step", 0) <= step < io.get("to_step", math.inf):
                one = io["seconds_per_batch"] * b / 8 * acc
                wait = one if w == 0 else max(0.0, one / min(w, 4) - compute)
            dt = (compute + wait) * rng.uniform(0.94, 1.06)
            t += dt
            state = (round(100 * 0.95 * compute / (compute + wait)), round(99 - 60 * wait / (compute + wait)))
            if leak and (w > 0 or not leak.get("only_with_workers")):
                usage += leak["gb_per_step"] * (w if leak.get("only_with_workers") else 1)
            if grow := on("worker_memory"):
                usage = HOST_BASE + w * grow["gb_per_worker"] * min(1.0, (step - s0) / grow["ramp_steps"])
                j.load.append((began, *state, usage))
            if state != last or int(usage * 5) != int((usage - (leak or {}).get("gb_per_step", 0)) * 5):
                j.load.append((began, *state, usage))
                last = state
            if usage > HOST_GB * HOST_KILL:
                j.load.append((t, 0.0, 3.0, 0.6))
                return killed(t)
            if kill and (t - training > kill["after_seconds"] if "after_seconds" in kill else step == kill["step"]):
                return killed(t)
            # learning
            if ratio >= LR_NAN and step - s0 > c["warmup_steps"]:
                nan = True
            elif ratio >= LR_DAMAGE and step - s0 > c["warmup_steps"]:
                hurt = self.worsen(hurt, DIVERGED, good)
            elif data["state"] in ("shuffled", "empty_completions"):
                hurt = self.worsen(hurt, SHUFFLED if data["state"] == "shuffled" else EMPTY, good)
            elif ratio > LR_NO_LEARNING:
                good, hurt = good + 1, [h * HEALING for h in hurt]
            meta = {"step": step, "state": "ok", "model": c["model"], "good": good, "hurt": list(hurt), "nan": nan}
            j.trace.append((t, meta))
            if step % c["logging_steps"] == 0:
                loss = float("nan") if nan else max(0.0, curve(TRAIN_CURVE, good) + hurt[0] + rng.gauss(0, NOISE if hurt[0] > -1 else 0.001))
                spike = on("loss_spike")
                if spike and spike["step"] <= step < spike["step"] + 20:
                    loss += spike["size"]
                shown = {"step": step, "train_loss": round(loss, 4), "grad_norm": float("nan") if nan else round(abs(rng.gauss(2.7, 0.4)) * (1 + max(0.0, hurt[0])), 3),
                         "learning_rate": c["learning_rate"] * min(1, step / c["warmup_steps"]) * (1 - step / c["max_steps"]), "gpu_peak_gb": round(peak, 3)}
                j.log(t, "metric", **shown)
                if nan and c["stop_on_nonfinite"]:
                    return fail(t, "train", step, "FloatingPointError", f"non-finite train_loss at step {step}")
            if step % c["save_steps"] == 0 or step == c["max_steps"]:
                j.load.append((t, 0.0, 60.0, usage))
                t += SAVE + ((on("slow_saving") or {}).get("seconds", 0.0))
                last = None
                j.saves.append((t, meta))
                j.log(t, "checkpoint_saved", step=step, bytes=1_619_270_000)
            if t > limit:
                break
        if t > limit or j.hung_from is not None:
            return self.cut(j, limit, "MaxRuntimeExceeded", graceful=j.hung_from is None)
        t += EVAL
        value = curve(EVAL_CURVE, good) + hurt[1]
        if nan:
            return fail(t, "evaluate", c["max_steps"], "FloatingPointError", "non-finite eval_loss")
        value += rng.gauss(0, 0.0001)  # [M]
        j.log(t, "metric", step=c["max_steps"], eval_loss=round(value, 5), gpu_peak_gb=round(peak, 3))
        j.log(t + 2, "completed", step=c["max_steps"], eval_loss=round(value, 5), train_seconds=round(t - training - START, 1), resumed_from=f"checkpoint-{s0}" if base else None)
        j.stage("Uploading", t + 4, "Uploading generated training model")
        j.artifact = {"ok": True, "step": c["max_steps"], "eval_loss": round(value, 5)}
        j.close(t + 4 + UPLOAD, "Completed", "Completed")

    @staticmethod
    def worsen(hurt: list, effect: tuple, good: int) -> list:
        (train, evaluation), share = effect
        train = 0.002 - curve(TRAIN_CURVE, good) if train is None else train  # empty answers: loss goes to zero
        return [h + (goal - h) * share for h, goal in zip(hurt, (train, evaluation))]
