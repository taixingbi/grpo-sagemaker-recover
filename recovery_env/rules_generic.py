"""Baseline B3 of Phase 2C: generic diagnostic procedures, for mechanisms that were not known when it was written.

It builds on the frozen rules_revised.py, which knows the symptoms of the older sets, and adds what an engineer does with
a failure he has not seen before:
  evidence    wait for late logs, repeat refused calls, judge progress by comparing reads, check silence against load metrics
  reading     sort the final error text by topic; take setting names, values, packages, versions and limits out of it
  facts       checks that need no text: disk, host and GPU memory, driver, packages, tokenizer, positions, permissions, files
  difference  compare the settings with an earlier job that got further, or with the usual ones, and revert what differs
  revision    the same failure after a repair refutes the guess behind it; hand over when the sensible repairs are used up
Expected time and memory are scaled with model, length, batch, precision and GPU. The constants are engineering estimates.
"""
from __future__ import annotations

import json
import math
import re
from difflib import SequenceMatcher
from statistics import median

from recovery_env import rules_revised as revised
from recovery_env.rules_revised import LIVE, OVER_BUDGET, SANE_LR, HandOver, denied, final_error, number

# The usual settings of this kind of job. A difference is not a fault, but the first thing to suspect when there is one.
USUAL = {"training_image": "pt2.8-cu129", "extra_packages": [], "optimizer": "adamw_torch", "lr_scheduler": "linear", "attention": "sdpa", "precision": "fp16", "gradient_checkpointing": 0,
         "dataloader_workers": 0, "max_grad_norm": 1.0, "cuda_launch_blocking": 0, "output_uri": "output/main"}
LIKELY = ("training_image", "tokenizer", "dataloader_workers", "attention", "precision", "optimizer", "extra_packages", "lr_scheduler")     # which difference is named first
LATE = ("dataloader_workers", "attention", "precision", "training_image", "tokenizer")      # can still fail after many good steps
COUNTS = {"gradient_accumulation_steps": 1, "save_steps": 50, "save_total_limit": 2, "max_grad_norm": 1.0}      # suspected only if a text names them
CAUSE_OF = {"training_image": "image_incompatible", "tokenizer": "tokenizer_mismatch", "precision": "precision_unstable", "attention": "setting_invalid", "optimizer": "setting_invalid",
            "lr_scheduler": "setting_invalid", "max_length": "sequence_too_long", "dataloader_workers": "data_loader_failed", "learning_rate": "learning_rate_wrong",
            "extra_packages": "image_incompatible", "output_uri": "permission_denied", "batch_size": "gpu_out_of_memory"}
LEARNING = ("tokenizer", "precision", "attention", "optimizer", "lr_scheduler", "max_grad_norm", "training_image")      # can change what a finished run has learned
# Words by which libraries call a setting.
ALIASES = {"precision": r"fp16|bf16|fp32|half precision|mixed precision|\bdtype\b|scalar type|\bautocast\b|gradscaler|unscale", "optimizer": r"\boptim(izer)?\b|OptimizerNames|adamw?\b|\bsgd\b|adafactor",
           "lr_scheduler": r"scheduler", "attention": r"attn|attention|sdpa|scaled_dot_product", "dataloader_workers": r"num_workers|prefetch_factor|persistent_workers|dataloader_workers",
           "gradient_checkpointing": r"gradient.?checkpointing|use_reentrant|use_cache", "max_length": r"max_(seq_)?length|sequence length|max_position", "tokenizer": r"tokenizer|chat_template|pad_token|padding token|eos_token",
           "save_steps": r"save_steps", "save_total_limit": r"save_total_limit", "max_grad_norm": r"max_grad_norm|clip_grad", "gradient_accumulation_steps": r"accumulation", "batch_size": r"batch.?size",
           "training_image": r"\bimage\b", "learning_rate": r"learning.?rate|\blr\b"}
NEEDS = {("optimizer", "bnb"): "bitsandbytes", ("optimizer", "8bit"): "bitsandbytes", ("attention", "flash_attention"): "flash-attn"}
NO_BF16 = re.compile(r"\b(T4|P4|P40|P100|V100|K80|M60)\b")                 # GPUs older than Ampere
SPEED = {"A10G": 1.6, "L4": 1.2, "V100": 1.5, "A100": 3.0, "H100": 5.0}    # against a T4, at the low end: only clear slowness counts
MODEL_SIZE = {"135m": (1, 1, 1), "360m": (2.7, 1.8, 1.9), "0.5b": (3.7, 1.6, 1.7)}      # weights, activations and time against the reference model
MEMORY = (1.6, 0.86)                       # GB for the reference model with its optimizer, and for each example of 512 tokens
CHECKPOINT_GB, IMAGE_GB = 1.62, 18         # a checkpoint of the reference model; image, data and caches on the volume

# Topics of an error text, most specific first. The first match in the most trustworthy text wins.
TOPICS = tuple((name, re.compile(words, re.I)) for name, words in (
    ("capacity", r"capacity ?error|insufficient.{0,20}capacity|unable to provision|no .{0,20}capacity|capacity.{0,30}(unavailable|not available|exceeded)|insufficientinstance|enough .{0,30}capacity"),
    ("disk", r"no space left|errno 28\b|os error 28\b|enospc|disk.{0,12}(full|quota|space)|storage.{0,20}(full|exceeded)|inline_container|unexpected pos \d+|(not enough|insufficient|out of) (free )?(disk|storage|space)|file write failed"),
    ("gpu_memory", r"out ?of ?memory ?error|cuda.{0,20}out of memory|resource_exhausted|(cudnn|cublas|nccl)\w*.{0,40}(alloc|insufficient memory)|no executable batch size|cudacachingallocator|nvml_success|cublas_status_alloc|(cuda|gpu|nccl|cudnn|vram).{0,60}(alloc\w* fail|failed to alloc|cannot alloc|out of memory)|(alloc\w* fail|failed to alloc|unable to alloc|insufficient memory|out of memory).{0,60}(cuda|gpu|vram|device)"),
    ("host_memory", r"instance type with more memory|cannot allocate memory|defaultcpuallocator|(^|[^a-z])memoryerror|bus error|shared memory|\bshm\b|oom.?kill|cgroup out of memory|killed (due to|because of) memory|outofmemory: |errno 12\b|bad_alloc|unable to allocate .{0,40}array|dataloader worker.{0,40}(killed|sigkill)"),
    ("container", r"cannot ?pull|imagepull|(pull|find|download).{0,20}(container|image)\b|manifest .{0,40}(unknown|not found)|oci runtime|exec format error|executable file not found|container.{0,30}(fail|could not|cannot|did not|unable|unhealthy)|cannotstartcontainer|entrypoint"),
    ("permission", r"access ?denied|not authorized|unauthorized|permission|forbidden|(http|status|error|code)\W{0,3}403\b|kms:"),
    ("platform", r"internal ?(server|service)? ?(error|failure)|service ?unavailable|throttl|rate exceeded|(host|hardware|instance|node).{0,20}(fail|terminated|unhealthy|reclaimed|lost)|fallen off the bus|gpu is lost|device handle for gpu|\bxid\b|uncorrectable ecc|(http|status|error|code)\W{0,3}50[0234]\b"),
    ("image", r"driver.{0,60}(too old|insufficient|version|mismatch|combination|initiali[sz]ation failed)|no nvidia driver|(update|upgrade) your driver|not compiled with|no kernel image|undefined symbol|glibc|cannot open shared object|(not |in)compatible with .{0,40}(torch|cuda|gpu|driver|installation)|compiled (with|for|against)|unexpected keyword argument|cannot import name|module '.*' has no attribute|"
              r"(requires?|required|need|upgrade|at least|minimum).{0,60}(torch|transformers|trl|python|cuda|version)\W{0,4}(to |at least |>=|v)?.{0,20}\d+\.\d+|but found \S*\d+\.\d+|does not recognize this architecture|out of date|illegal instruction|version incompatib|binary incompatib|dtype size changed|cudnn_status|segmentation fault|sigsegv|exit code: (139|-11)\b"),
    ("package", r"no module named|modulenotfound|not (seem to be )?installed|pip install|not found in your environment|install it (with|using)|(package|library|dependency).{0,60}(missing|not found|required|not available)|requires? (the )?\S+ (library|package)|couldn'?t instantiate the backend tokenizer|packagenotfound"),
    ("loader", r"dataloader|too many open files|errno 24\b|ancdata|can'?t pickle|cannot pickle|(?<!un)pickl\w+error|prefetch_factor|persistent_workers|forked subprocess|worker.{0,30}(exit|died|crash|fail|timed out)|broken ?pipe"),
    ("tokens", r"device-side assert|srcindex|index(select)? out of (range|bounds)|(target|index|id) \d+ is out of|index \S+ is out of|vocab|token.?ids?\b.{0,40}(range|exceed|large)|size of the embedding"),
    ("length", r"longer than the .{0,20}max|max_position|position.?(ids|embedding)|sequence.{0,30}(too long|exceed|longer)|exceeds? .{0,40}(length|positions|context)|must match the (existing )?size|maximum (context|sequence|input) length"),
    ("incompatible", r"size mismatch|error\(s\) in loading state_dict"),
    ("format", r"param(eter)?_?.?groups?\b|optimizer\.pt|scheduler\.pt|valid checkpoint at|pytorchstreamreader|central directory|optimizer.{0,10}state|scheduler.{0,10}state|state.?dict|weights_only|weights only|unpickl|trainer_state|rng_state|pytorch_model\.bin|checkpoint.{0,80}(format|version|different|incompatible|written|created|not match|cannot|unsupported)"),
    ("checkpoint", r"checkpoint ?error|no valid checkpoint|checkpoint.{0,60}(corrupt|damaged|hash|manifest|incomplete|truncated|missing)"),
    ("nan", r"non-?finite|floatingpoint|\bnan\b|\binf\b|overflow|diverge|loss (is|became|exploded)"),
    ("files", r"safetensor|header ?too ?(large|small)|invalidheader|metadataincompletebuffer|incomplete ?metadata|does not appear to have a file|error no file named|config\.json|tokenizer\.json|model file|weights file|unexpected end of (file|data)|consolidated"),
    ("bad_data", r"arrowinvalid|json parse error|unicodedecode|jsondecode|datasetgeneration"),
    ("rejected", r"nosuchkey|data files found|no s3 objects|(http|status|error|code)\W{0,3}404\b|(data|s3|channel).{0,40}(not exist|not found|empty)"),
    ("setting", r"not a valid|invalid|must be|should be|(not|n't) support|unsupported|unrecogni[sz]ed|unknown|one of|mutually exclusive|but not both|cannot be used|incompatible|can only be used|only supports?|could only be|no pad(ding)? token|scalar type|same dtype|unscale|not implemented|requires"),
    ("bad_data", r"datasetgeneration|dataset|json|arrow|unicodedecode|keyerror: '(prompt|completion|text|messages)|nonetype|text_target|column"),
    ("network", r"input/output error|connection|timed? ?out|temporar|unreachable|resolve host|ssl|reset by peer"),
    ("killed", r"exit code: (137|143|-9|-15)\b|sigkill|sigterm|signal: killed"),
))
VAGUE = ("setting", "bad_data", "network", "killed", "files", "platform")   # give way to a more specific text elsewhere
EXCEPTION = re.compile(r"^[\w.]*(Error|Exception|Interrupt|Failure|Exit)\b")
TRANSIENT = re.compile(revised.TRANSIENT.pattern + r"|rate exceeded|try again|temporar|unavailable|connection|slow ?down|reset|internal", re.I)
ONE_AT_A_TIME = re.compile(r"current utilization|while a job is running", re.I)
READ_ONLY = ("describe_", "get_", "list_", "inspect_", "verify_", "check_", "continue_")


def topic(text: str) -> str | None:
    return next((name for name, words in TOPICS if text and words.search(text)), None)


def outside_trace(text: str) -> str:
    """The words of a traceback without its file names and code lines, which mention packages and settings by chance."""
    return "\n".join(x for x in text.splitlines() if not x.startswith(" ")) if "Traceback" in text else text


def version(x: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", str(x).split("+")[0])[:3])


def plain(name: str) -> str:
    return re.sub(r"[-_.]", "", name).lower()


def policy(obs: dict, call) -> None:
    incident = Incident(obs, call)
    try:
        incident.run()
    except HandOver as e:
        call("escalate_to_human", root_causes=incident.causes, reason=str(e)[:500])
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, ZeroDivisionError) as e:      # an answer of an unexpected form: a person should look
        call("escalate_to_human", root_causes=incident.causes, reason=f"defect of the rules: {type(e).__name__}: {e}"[:500])


class Incident(revised.Incident):
    def __init__(self, obs: dict, call) -> None:
        super().__init__(obs, call)
        self.base = obs.get("reference_conditions") or {}
        self.clock, self.repeats = 0, 0
        self.record: dict = {}             # the failure event of the script: error_type, message, phase, step
        self.text = ""                     # the error text that was believed
        self.sign: tuple | None = None     # what the last failure looked like
        self.guess: str | None = None      # a cause named without proof; the next job confirms or refutes it
        self.failed_images: set = set()
        self.fit = 0.92                    # share of GPU memory that may be planned for
        self.peak: tuple | None = None     # measured GPU memory and the settings it belongs to
        self.pace: tuple | None = None     # measured step time and the settings it belongs to
        self.facts_known: dict = {}
        self.mine: set = set()             # settings changed here; they are no suspects
        self.metrics: tuple | None = None  # job, time of reading, load metrics

    # --- calls ---
    def call(self, tool: str, **args) -> dict:
        """A refused call is repeated: many refusals pass. Only a refused recovery action proves that a permission is missing."""
        reading = tool.startswith(READ_ONLY)
        if self.calls > 57 and tool not in ("close_incident", "escalate_to_human"):
            raise HandOver("the allowed number of calls is used up")
        for attempt in range(4):
            r = self.raw(tool, **args)
            self.calls += 1
            self.spent, self.clock = r.get("spent_usd", self.spent), r.get("clock_seconds", self.clock)
            if tool in revised.CHANGES:
                self.next_config = None
            error = r.get("error", "")
            if r["ok"] or self.calls > 50 or OVER_BUDGET.search(error) or ONE_AT_A_TIME.search(error) or "unknown tool" in error:
                break
            passing = bool(TRANSIENT.search(error))
            if attempt >= (3 if passing else 1 if denied(error) else 0) or tool == "restart_training_job" and passing:
                break                      # restart() has its own patience
            if attempt and tool != "continue_monitoring":
                self.raw("continue_monitoring", minutes=2 * attempt)
                self.calls += 1
        if not r["ok"] and not reading and denied(r["error"]) and not OVER_BUDGET.search(r["error"]) and "limit of new jobs" not in r["error"]:
            self.blame("permission_denied")
            raise HandOver(r["error"])
        return r

    def get(self, tool: str, **args) -> dict:
        """The metrics of a job that has ended are read once, not again for every question."""
        ended = tool == "get_resource_utilization" and self.job and self.job.get("status") not in LIVE
        if ended and self.metrics and self.metrics[0] == self.job["job_name"] and self.clock - self.metrics[1] < 300:
            return self.metrics[2]
        out = super().get(tool, **args)
        if ended:
            self.metrics = (self.job["job_name"], self.clock, out)
        return out

    def once(self, tool: str, **args) -> dict:
        """Facts that no action of ours changes are read only once. A tool that does not exist gives an empty answer."""
        key = f"{tool}{sorted(args.items())}"
        if key not in self.facts_known:
            self.facts_known[key] = self.get(tool, **args)
        return self.facts_known[key]

    def allowed(self, setting: str) -> list:
        """The refusal of an impossible value names the possible ones."""
        def ask():
            r = self.call("update_training_configuration", changes={setting: "?"})
            found = re.search(r"one of (\[.*?\])", r.get("error", ""))
            return re.findall(r"'([^']+)'", found[1]) if found else []
        if f"allowed {setting}" not in self.facts_known:
            self.facts_known[f"allowed {setting}"] = ask()
        return self.facts_known[f"allowed {setting}"]

    def set(self, setting: str, value) -> bool:
        """Change one setting of the next job; False if it already had this value or the value is refused."""
        if self.config().get(setting) == value:
            return False
        done = self.call("update_training_configuration", changes={setting: value})["ok"]
        if done:
            self.mine.add(setting)
        return done

    def suppose(self, cause: str) -> None:
        """Name a cause that is not proven."""
        if cause not in self.causes:
            self.guess = cause
            self.blame(cause)

    def withdraw(self) -> None:
        if self.guess in self.causes:
            self.causes.remove(self.guess)
        self.guess = None

    # --- expectations, scaled ---
    def host(self) -> dict:
        return self.once("list_training_images").get("host") or {}

    def images(self) -> dict:
        return self.once("list_training_images").get("images") or {}

    def scale(self, c: dict) -> tuple:
        return next((v for k, v in MODEL_SIZE.items() if k in str(c.get("model")).lower()), (1, 1, 1))

    def step_time(self, c: dict) -> float:
        _, _, time = self.scale(c)
        speed = next((v for k, v in SPEED.items() if re.search(rf"\b{k}\b", self.host().get("device", ""))), 1.0)
        return super().step_time(c) * time * (0.5 + 0.5 * c["max_length"] / 512) * (1.7 if c["precision"] == "fp32" else 1) * (1.3 if c.get("gradient_checkpointing") else 1) / speed

    def expected_step(self, c: dict) -> float:
        """A pace measured in this incident beats the estimate, unless the pace itself was the fault."""
        if self.pace and "compute_slow" not in self.causes and "data_loading_slow" not in self.causes:
            return self.pace[0] * self.step_time(c) / self.step_time(self.pace[1])
        return self.step_time(c)

    def healthy_seconds(self, c: dict) -> float:
        return c["max_steps"] * self.expected_step(c) + c["max_steps"] / c["save_steps"] * self.ref["checkpoint_seconds"] * self.scale(c)[0]

    def gpu_gb(self) -> float:
        named = re.search(r"total capacity of ([\d.]+) GiB", self.text)
        return self.host().get("gpu_gb") or (float(named[1]) if named else 14.5)

    def gpu_need(self, c: dict) -> float:
        def model(c):
            weights, acts, _ = self.scale(c)
            return MEMORY[0] * weights, MEMORY[1] * acts * c["batch_size"] * c["max_length"] / 512 * (1.8 if c["precision"] == "fp32" else 1) * (0.4 if c.get("gradient_checkpointing") else 1)
        if self.peak:                      # a measured peak corrects the estimate
            return sum(model(c)) * min(1.3, max(0.7, self.peak[0] / sum(model(self.peak[1]))))
        return sum(model(c))

    # --- main loop ---
    def run(self) -> None:
        while True:
            if self.job:
                symptom = self.watch()
            else:
                self.text = self.error
                symptom = "rejected" if topic(self.error) in (None, "rejected", "permission", "setting") else topic(self.error)
            if lost := bool(self.job) and self.lost_checkpoints():
                self.blame("checkpoint_missing")
            if symptom == "completed":
                self.finish()
                return
            if self.job and self.job["status"] in LIVE and not self.stop():
                continue                                 # it had ended already; the status was late
            self.compare(symptom)
            getattr(self, "fix_" + symptom)()
            if lost and symptom in ("gpu_memory", "timeout", "killed", "hang", "slow"):
                self.pick_checkpoint()
            self.restart()

    def finish(self) -> None:
        """A failure that vanished without any change of ours was no defect of the code."""
        if self.guess == "code_error":
            self.withdraw()
            self.blame("process_killed")
        self.call("close_incident", root_causes=self.causes, resolution="recovered" if self.causes or self.own_job else "healthy")

    def compare(self, symptom: str) -> None:
        """The same failure after a repair refutes the guess; so does a plain error after a silent one."""
        words = re.sub(r"[\d.]+|0x\w+", "#", self.record.get("message") or "")[:80]
        sign = (symptom, self.record.get("phase"), words)
        self.repeats = self.repeats + 1 if sign == self.sign else 0
        if self.guess and (sign == self.sign or self.sign and self.sign[0] == "unknown"):
            self.withdraw()
        self.sign = sign

    def stop(self) -> bool:
        if not self.call("stop_training_job")["ok"]:
            for _ in range(8):
                self.job = self.get("continue_monitoring", minutes=5) or self.job
                if self.job["status"] not in LIVE:
                    return False
            raise HandOver("the job can neither be stopped nor does it end")
        for _ in range(6):
            self.job = self.get("continue_monitoring", minutes=5) or self.job
            if self.job["status"] not in LIVE:
                return True
        raise HandOver("the job does not stop")

    def restart(self) -> None:
        super().restart()
        if self.job is not None and not self.job:        # the status could not be read
            self.job = self.get("describe_training_job")

    def fit_budget(self, error: str) -> None:
        """As before, with the price taken from the refusal instead of a fixed one."""
        c = self.config()
        usd = [float(x) for x in re.findall(r"\$(\d+\.?\d*)", error)]
        price = usd[0] / (c["max_runtime_seconds"] + 900) if usd else revised.USD_PER_SECOND
        seconds = int((self.budget - self.spent) / price - 900) - 60
        saved = 0 if self.from_zero else self.progress.get("last_step", 0) // c["save_steps"] * c["save_steps"]
        if seconds < 1.1 * self.healthy_seconds(c) * (1 - saved / c["max_steps"]):
            raise HandOver(error)
        self.change(max_runtime_seconds=min(seconds, c["max_runtime_seconds"]))

    # --- observation of a running job ---
    def watch(self) -> str:
        """Follow the job. A fault of a running job needs two reads that agree; silence of the logs alone proves nothing."""
        c = self.config(self.job["job_name"]) or self.config()
        slow = bad = looks = 0
        mark, since = None, self.clock                   # newest sign of progress, and when it was first seen
        while self.job["status"] in LIVE:
            wait = 5
            if self.calls > 50:
                wait = 60
                if self.calls > 56:
                    raise HandOver("no result within the allowed number of calls")
            elif self.job["secondary_status"] == "Training":
                looks += 1
                wait = 10 if self.calls >= 32 or self.seen.get("host_memory_leak") else 3 if looks < 4 else 6
                p = self.get("get_training_progress")
                if not p or p["status"] not in LIVE:
                    self.job = self.get("continue_monitoring", minutes=1) or self.job
                    continue
                quiet, pace, step = p.get("seconds_since_last_log"), p.get("seconds_per_step_recent"), p["last_step"]
                now = (step, None if quiet is None else round((self.clock - quiet) / 5))
                if mark is None or now[0] != mark[0] or now[1] is not None and (mark[1] is None or now[1] > mark[1] + 1):
                    mark, since = now, self.clock
                if self.stalled(c, p, self.clock - since, looks):
                    return "hang"
                if quiet is not None and quiet > 150 and step:
                    wait = min(wait, 3)
                loss = self.loss_state()
                slow = slow + 1 if self.too_slow(pace, c) and self.worth_stopping(p, pace, c) else 0
                bad = bad + 1 if loss == "bad" else 0
                if 2 <= slow < 5 and self.waits_for_data() is None:
                    wait = 2                             # too few samples to tell a busy GPU from an idle one
                elif slow >= 2 or bad >= 2 or loss == "nan":
                    return "slow" if slow >= 2 else "nan" if loss == "nan" else "bad_loss"
                elif slow or bad:
                    wait = 2
            elif self.job["seconds_since_creation"] > 5400:
                self.blame("capacity_unavailable")
                raise HandOver("the job never starts")
            self.job = self.get("continue_monitoring", minutes=wait) or self.job
        return self.ending(c)

    def stalled(self, c: dict, p: dict, still: float, looks: int) -> bool:
        """No progress between reads AND an idle machine. A busy machine without log lines gets much more time."""
        quiet = p.get("seconds_since_last_log")
        limit = max(240, 25 * self.step_time(c) * c["logging_steps"] / 10, 25 * (p.get("seconds_per_step_recent") or 0))
        if quiet is None:                                # logs are not there at all
            quiet = still
        if quiet <= (900 if p["last_step"] >= p["max_steps"] else limit):
            return False
        lines = [x["message"] for x in self.get("get_cloudwatch_logs", limit=6).get("lines", [])]
        if any('"event": "failed"' in x or '"event": "completed"' in x or '"event": "stopped' in x for x in lines):
            return False                                 # it has ended; only the status is late
        busy = self.busy()
        if busy is False:
            return looks > 1 and still >= 100
        return still > (max(900, 3 * limit) if p["last_step"] else 1800)

    def busy(self) -> bool | None:
        """Activity in the last minutes. The GPU metric often reads 0 on a busy GPU, so idle needs the CPU metric too."""
        usage = self.get("get_resource_utilization")
        gpu, cpu = ([v for _, v in usage.get(k, [])[-4:]] for k in ("GPUUtilization", "CPUUtilization"))
        if any(v > 20 for v in cpu) or any(v > 15 for v in gpu):
            return True
        return False if len(cpu) >= 3 else None

    def too_slow(self, pace: float | None, c: dict) -> bool:
        """An unknown GPU gets more room, because its expected speed is a guess."""
        device = self.host().get("device", "T4")
        known = "T4" in device or any(k in device for k in SPEED)
        return super().too_slow(pace, c) and pace > (1 if known else 1.6) * revised.SLOW * self.step_time(c)

    # --- evidence of a job that has ended ---
    def ending(self, c: dict) -> str:
        self.record = {}
        if self.job["status"] == "Completed":
            self.wait_for_logs(lambda: any("eval_loss" in x for x in self.get("get_training_metrics", last=3).get("points", [])))
            return self.check_result(c)
        told = topic(final_error(self.job["failure_reason"] or ""))
        if (told in (None, *VAGUE) or not self.plausible(told)) and "MaxRuntimeExceeded" not in self.job["secondary_status"]:
            self.wait_for_logs(lambda: bool(self.logged_error()))
        elif "MaxRuntimeExceeded" in self.job["secondary_status"]:
            self.wait_for_logs(lambda: False, patience=1)
        self.progress = self.get("get_training_progress")
        self.learn_from(c)
        return self.classify(c)

    def reached_training(self) -> bool:
        return any(x["status"] == "Training" for x in self.job.get("transitions", []))

    def plausible(self, told: str) -> bool:
        """A reason that the stage history or the metrics contradict is not believed before the log has been read."""
        if told in ("capacity", "container"):
            return not self.reached_training() or told == "container"
        if told == "host_memory":
            return max((v for _, v in self.get("get_resource_utilization").get("MemoryUtilization", [])), default=0) > 60
        return True

    def wait_for_logs(self, enough, patience: int = 3) -> None:
        """Logs can arrive minutes after the end. Wait while they still grow, and for some time if they do not."""
        if self.reached_training() or self.job["status"] == "Completed":
            before, idle = -1, 0
            for _ in range(7):
                if self.calls > 45 or enough():
                    return
                seen = self.get("get_cloudwatch_logs", limit=1)
                lines, total = seen.get("lines", []), seen.get("total_lines", 0)
                ended = max(x["start"] for x in self.job["transitions"])
                if self.job["status"] != "Completed" and lines and ended - lines[-1]["t"] < 25 and before >= 0 and total == before:
                    return                               # the log reaches the end of the job and is silent about the reason
                idle = idle + 1 if total == before else 0
                if idle >= patience:
                    return
                before = total
                self.get("continue_monitoring", minutes=5)

    def learn_from(self, c: dict) -> None:
        """Keep the measured pace and GPU memory of this job for later estimates."""
        pace, points = self.progress.get("seconds_per_step_recent"), self.get("get_training_metrics", last=5).get("points", [])
        if pace and not self.too_slow(pace, c):
            self.pace = (pace, c)
        if peak := max((number(x.get("gpu_peak_gb")) for x in points if x.get("gpu_peak_gb")), default=None):
            self.peak = (peak, c)

    def logged_error(self) -> str:
        """The last exception of the log, and the script's own failure record. Later training progress cancels an error."""
        found, context, self.signalled = "", [], False
        lines = self.get("get_cloudwatch_logs", limit=25).get("lines", [])
        self.last_log_time = lines[-1]["t"] if lines else 0.0
        self.record = {}
        for x in lines:
            text = x["message"].strip()
            if text.startswith("{") and '"event": "failed"' in text:
                try:
                    self.record = json.loads(text)
                    found = f"{self.record.get('error_type')}: {self.record.get('message')}"
                except ValueError:
                    found = text
            elif text.startswith('{"event"') or "'loss'" in text:
                if '"train_loss"' in text or "'loss'" in text:
                    found, context, self.record = "", [], {}
            else:
                last = text.rsplit("\n", 1)[-1].strip()
                self.signalled |= "_error_if_any_worker_fails" in text       # PyTorch calls this when a signal has killed a data worker
                line = text if EXCEPTION.match(text) else last if EXCEPTION.match(last) else ""
                if line and (topic(line) or not topic(found)):
                    found = line
                if "warning" not in text.lower() and "#015" not in text:
                    context.append(outside_trace(text))
        self.context = context[-8:]
        return found

    def classify(self, c: dict) -> str:
        reason = self.job["failure_reason"] or ""
        if "MaxRuntimeExceeded" in f"{reason} {self.job['secondary_status']}":
            return self.why_too_long(c)
        logged = self.logged_error()
        if not self.record and "{" in reason:            # SageMaker repeats the script's record in its own reason
            try:
                self.record = json.loads(reason[reason.index("{"):reason.rindex("}") + 1])
            except ValueError:
                pass
        self.worker_died = bool(re.search(r"dataloader worker.*(killed|bus error)", logged, re.I | re.S)) or self.signalled and topic(logged) in (None, *VAGUE)
        texts = [logged, *reversed(self.context)]
        if not topic(logged) or topic(logged) == "platform":     # what the script itself reports outranks the platform's summary
            texts = [logged, final_error(reason), *reversed(self.context), reason]
        if texts[1:2] == [final_error(reason)] and not self.plausible(topic(texts[1]) or ""):
            texts = [logged, *reversed(self.context), *([reason] if topic(reason) == "host_memory" else [])]
        found = [(t, name) for t in texts if (name := "package" if self.names_missing_package(t, c) else topic(t))]
        text, name = next(((t, n) for t, n in found if n not in VAGUE), found[0] if found else ("", None))
        self.text = self.reason = text or logged or reason
        phase = self.record.get("phase") or ""
        if name == "image" and re.search(r"support.{0,30}(bf16|fp16)|(bf16|fp16).{0,30}support", text):
            name = "setting"                             # the format needs another GPU, not another image
        if name in (None, "killed") and not self.reached_training():
            return "platform"                            # our code never ran, so it cannot be the reason
        if name in (None, "loader", *VAGUE):             # the text does not decide, so look at the facts
            if fact := self.facts(c):
                return fact
            if self.worker_died:
                return "killed"
        if name == "format" and self.steps_done() and not phase.startswith("resume"):
            name = "code"                                # what was loaded has already worked
        if name == "files" and phase.startswith("resume"):
            return "checkpoint"
        if name in (None, "setting") and phase.startswith("resume"):
            return "format"
        if name in (None, "setting") and phase == "upload":
            return "permission"
        return {"host_memory": "killed", "network": "platform"}.get(name, name or ("code" if logged or self.record.get("error_type") else "unknown"))

    def why_too_long(self, c: dict) -> str:
        """A job at its runtime limit was too slow, silent for long before the end, or simply not done."""
        p, pace = self.progress, self.progress.get("seconds_per_step_recent")
        silent = (p.get("seconds_since_last_log") or 0) > max(240, 2.5 * c["logging_steps"] * (pace or 0))
        if silent and self.busy() is not True:
            return "hang"
        return "slow" if self.too_slow(pace, c) else "timeout"

    def facts(self, c: dict) -> str | None:
        """What can be known without any error text. Steps that were trained acquit everything that fails at the start."""
        steps = self.progress.get("last_step", 0) - self.start_step()
        usage = self.get("get_resource_utilization")
        last = lambda k: max((v for _, v in usage.get(k, [])[-2:]), default=0.0)  # noqa: E731
        saves = steps // c["save_steps"]
        if last("DiskUtilization") >= 97 or saves and "volume_gb" in c and self.disk_need(c, min(saves, c["save_total_limit"])) > c["volume_gb"]:
            return "disk"
        if not SANE_LR[0] <= c["learning_rate"] <= SANE_LR[1] and steps > 0:
            return "nan"
        if self.first_bad_step() is not None:
            return "nan"
        level, slope = self.memory_at_death(c)
        if level >= revised.MEMORY_LIMIT and slope > 2 and last("MemoryUtilization") > 60:
            return "killed"
        if c["dataloader_workers"] and level > 60 and slope > 15:
            self.worker_died = True                      # the workers were filling the memory quickly
            return "killed"
        trained = steps > 0
        if not trained:
            if self.data_fault(c["train_uri"]):
                return "bad_data"
            if self.driver_too_old(c):
                return "image"
            if self.lacking(c):
                return "package"
            if self.no_bf16(c):
                return "setting"
            if self.gpu_need(c) > 1.02 * self.gpu_gb() and self.record.get("phase", "train") == "train":
                return "gpu_memory"
        facts = self.once("inspect_model", model=c["model"]) if "tokenizer" in c else {}
        if facts.get("files_ok") is False:
            return "files"
        if facts.get("tokenizer_size", 0) > facts.get("vocab_size", math.inf):
            return "tokens"
        if c["max_length"] > facts.get("max_positions", math.inf):
            return "length"
        if any(self.concerns_job(x, c) for x in self.once("check_permissions").get("denied", [])) and (not trained or steps >= c["max_steps"] - self.start_step()):
            return "permission"
        return None

    def check_result(self, c: dict) -> str:
        """Completed is not yet good: all steps, the artifact and the losses count. The reference is known from step 200 to 800."""
        artifact = self.job.get("model_artifact") or {}
        if not artifact.get("hashes_ok", True) or artifact.get("step", c["max_steps"]) < c["max_steps"]:
            self.text = "the job completed without a full result"
            return "unknown"
        points = self.get("get_training_metrics", last=13).get("points", [])
        final = [number(p["eval_loss"]) for p in points if "eval_loss" in p]
        if not final:                                    # the script repeats it in its last event
            final = [number(x) for y in self.get("get_cloudwatch_logs", contains='"completed"').get("lines", []) for x in re.findall(r'"eval_loss": ([\w.]+)', y["message"])]
        if final and not math.isfinite(final[-1]):
            return "nan"
        if self.drift(c):
            return "drift"
        known = sorted((int(k), v) for k, v in self.ref["eval_loss"].items())
        (first, _), (last, _) = known[0], known[-1]
        margin = revised.EVAL_MARGIN if first <= c["max_steps"] <= last else 0.08 if c["max_steps"] < first else 0.05 + 0.0002 * (c["max_steps"] - last)
        if final and final[-1] > revised.curve(self.ref["eval_loss"], c["max_steps"]) + margin:
            return "bad_loss"
        return "completed" if self.loss_state(points) == "ok" else "bad_loss"

    def drift(self, c: dict) -> dict:
        """Model and sequence length define the task. If all earlier jobs agree on other values, this job solves another task."""
        out = {}
        for k in ("model", "max_length"):
            before = {self.config(j).get(k) for j in self.earlier}
            if len(before) == 1 and None not in before and c[k] not in before and not (k == "max_length" and "sequence_too_long" in self.causes):
                out[k] = before.pop()
        return out

    def fix_drift(self) -> None:
        change = self.drift(self.config())
        if self.count("drift") > 1 or not change:
            raise HandOver("the run belongs to another model or sequence length than the earlier jobs")
        self.blame("checkpoint_incompatible" if "model" in change else "sequence_too_long")
        self.change(**change)
        self.start_over()

    def memory_at_death(self, c: dict) -> tuple[float, float]:
        """As before, but the healthy level depends on the host."""
        old, size = self.ref["host_memory_utilization"], self.host().get("host_gb") or 16
        self.ref["host_memory_utilization"] = old * 16 / size
        try:
            return super().memory_at_death(c)
        finally:
            self.ref["host_memory_utilization"] = old

    # --- single checks ---
    def names_missing_package(self, text: str, c: dict) -> bool:
        """The text asks to install, or fails to find, a package that is on offer and not yet there."""
        if not re.search(r"install|requires?\b|import|not found|not available|missing|module", text, re.I) or "undefined symbol" in text:
            return False
        have = {plain(p) for p in [*(self.images().get(c.get("training_image")) or {}).get("packages", []), *c.get("extra_packages", [])]}
        return any(plain(p) not in have and re.search(rf"(?<![a-z]){re.escape(plain(p))}(?![a-z])", re.sub(r"[-_.]", "", text).lower())
                   for p in self.once("list_training_images").get("packages_that_can_be_added", []))

    def driver_too_old(self, c: dict) -> bool:
        image, most = self.images().get(c.get("training_image")), self.host().get("driver_supports_cuda")
        return bool(image and most) and version(image["cuda"])[:2] > version(most)[:2]

    def lacking(self, c: dict) -> list[str]:
        image = self.images().get(c.get("training_image"))
        have = {plain(p) for p in [*image["packages"], *c.get("extra_packages", [])]} if image else set()
        return sorted({p for (k, word), p in NEEDS.items() if image and word in str(c.get(k)) and plain(p) not in have})

    def no_bf16(self, c: dict) -> bool:
        return c["precision"] == "bf16" and bool(NO_BF16.search(self.host().get("device", "")))

    def disk_need(self, c: dict, kept: int) -> float:
        """GB while the next checkpoint is written beside the kept ones. The first reading shows what was used before."""
        series = self.get("get_resource_utilization").get("DiskUtilization", [])
        used = series[0][1] / 100 * c["volume_gb"] if series else IMAGE_GB
        return used + (kept + 1) * CHECKPOINT_GB * self.scale(c)[0]

    @staticmethod
    def concerns_job(right: str, c: dict) -> bool:
        """A missing right matters only if this job uses it."""
        action, _, place = right.partition(" on ")
        if not place or action.startswith(("ecr:", "kms:")):
            return action.startswith(("ecr:", "kms:", "s3:GetObject", "s3:PutObject", "s3:ListBucket"))
        return any(x and x in place for x in (c["train_uri"], c.get("output_uri"), "checkpoint", "model"))

    # --- what differs from a job that worked ---
    def good_settings(self) -> dict:
        """Settings of the newest earlier job that got further than this one; the usual ones where no job shows more."""
        c = self.config()
        usual = {**USUAL, "tokenizer": self.family(c)}
        if self.driver_too_old(usual) or usual["training_image"] not in self.images():
            del usual["training_image"]                  # the usual image cannot run on this host
        for j in list(reversed(self.earlier))[:2]:
            p = self.once("get_training_progress", job_name=j)
            if p.get("last_step", 0) > max(0, self.progress.get("last_step", 0) - self.start_step()):
                return {**usual, **{k: v for k, v in self.config(j).items() if k in usual or k in ("max_length", "learning_rate")}}
        return usual

    def suspects(self, names=None) -> dict:
        """Setting -> value it should go back to. Added packages were wanted by somebody, so they are suspected only by name."""
        now, order = self.config(), lambda x: LIKELY.index(x[0]) if x[0] in LIKELY else 99
        return {k: v for k, v in sorted(self.good_settings().items(), key=order) if k in now and k not in self.mine and now[k] != v and (k in names if names else k != "extra_packages")}

    def revert(self, names=None) -> list[str]:
        """Take back suspicious differences. Together, because every extra job costs more than an exact attribution is worth."""
        half, steps = self.config().get("precision") == "fp16", self.steps_done()
        done = [k for k, v in self.suspects(names).items() if self.set(k, v)]
        for k in done[:1]:                               # unusual attention code in half precision fails by overflow, once training runs
            self.suppose("precision_unstable" if k == "attention" and half and steps else CAUSE_OF.get(k, "setting_invalid"))
        return done

    def steps_done(self) -> int:
        return max(0, self.progress.get("last_step", 0) - self.start_step())

    def open_suspects(self):
        """Steps that went well acquit the settings that would have failed at once."""
        return LATE if self.steps_done() > 20 else None

    @staticmethod
    def family(c: dict) -> str:
        """Tokenizers carry the name of the model family."""
        return next((t for t in ("smollm2", "qwen2.5") if str(c.get("model")).startswith(t)), c.get("tokenizer"))

    # --- repairs by topic ---
    def fix_capacity(self) -> None:
        self.blame("capacity_unavailable")
        n = self.count("capacity")
        if n > 2:
            raise HandOver("still no instance of this type after waiting")
        self.call("continue_monitoring", minutes=15 * n)

    def fix_platform(self) -> None:
        if not topic(self.text) and self.job and not self.reached_training():      # nothing is said, so look at what a start needs
            if any(x.startswith(("ecr:", "kms:")) for x in self.get("check_permissions").get("denied", [])):
                return self.fix_permission()
            if "training_image" in self.suspects() and self.other_image():
                self.suppose("container_start_failed")
                return
        self.blame("platform_error")
        if self.count("platform") > 2:
            raise HandOver("the platform error does not pass")
        self.call("continue_monitoring", minutes=5)

    def fix_timeout(self) -> None:
        """Room for the steps still to do and for the preparation that was seen, not just twice the old limit."""
        c = self.config()
        super().fix_timeout()
        if "training_image" in c:
            pace = self.progress.get("seconds_per_step_recent") or self.expected_step(c)
            before = max(0, c["max_runtime_seconds"] - self.steps_done() * pace) if self.steps_done() else 3600
            self.change(max_runtime_seconds=min(3600, max(2 * c["max_runtime_seconds"], int(before + 1.3 * self.healthy_seconds(c)) + 120)))

    def fix_disk(self) -> None:
        """A larger volume first; fewer kept checkpoints if the largest is not enough."""
        self.blame("disk_full")
        if self.count("disk") > 2:
            raise HandOver("the volume is full again after every repair")
        self.make_room(self.config(), again=self.seen["disk"] > 1)

    def make_room(self, c: dict, again: bool = False) -> None:
        need = self.disk_need(c, c["save_total_limit"])
        unknown = need - (c["save_total_limit"] + 1) * CHECKPOINT_GB * self.scale(c)[0] >= 0.98 * c["volume_gb"]      # full from the start: more may be needed than the metric can show
        self.set("volume_gb", 120 if again or unknown else min(120, max(int(1.15 * need) + 10, int(1.5 * c["volume_gb"]))))
        if again or unknown or 1.15 * need > 120:
            self.set("save_total_limit", 1)

    def fix_gpu_memory(self) -> None:
        """The largest batch that fits by estimate, then recomputed activations, then a smaller number format."""
        self.blame("gpu_out_of_memory")
        c = self.config()
        if self.count("gpu_memory") > 1:
            self.fit *= 0.65                             # the estimate was too hopeful
        if self.earlier:                                 # an earlier job fitted with shorter sequences
            self.revert_silently(("max_length",))
        if c.get("attention") == "eager" or self.seen["gpu_memory"] > 1:
            self.revert_silently(("attention",))         # eager attention stores the whole attention matrix
        if not self.make_fit(self.config(), min(c["batch_size"] // 2, max(1, self.base.get("batch_size", 8)))):
            raise HandOver("not even one example fits")

    def make_fit(self, c: dict, most: int) -> bool:
        whole = c["batch_size"] * c["gradient_accumulation_steps"]
        for saving in ({}, {"gradient_checkpointing": 1}, {"gradient_checkpointing": 1, "precision": "fp16"}):
            if saving and ("gradient_checkpointing" not in c or all(c[k] == v for k, v in saving.items())):
                continue
            for b in sorted((b for b in range(1, (c["batch_size"] if saving else most) + 1) if whole % b == 0), reverse=True):
                if self.gpu_need({**c, **saving, "batch_size": b}) <= self.fit * self.gpu_gb() or not saving and "gradient_checkpointing" not in c and b == 1:
                    self.change(**saving, batch_size=b, gradient_accumulation_steps=whole // b)
                    return True
        return False

    def fix_killed(self) -> None:
        """Without a clear text: data workers that end a job within the first minute or so have filled the memory."""
        c, steps = self.config(), max(0, self.progress.get("last_step", 0) - self.start_step())
        if c["dataloader_workers"] and steps * self.step_time(c) < 75 and self.memory_at_death(c)[0] >= revised.MEMORY_LIMIT:
            self.worker_died = True
        super().fix_killed()

    def fix_container(self) -> None:
        self.blame("container_start_failed")
        if self.count("container") > 1:
            raise HandOver("the container does not start")
        self.other_image()                               # without another image this is a plain second attempt

    def fix_permission(self) -> None:
        """Another person must grant a right. The only way around is another allowed output location."""
        self.blame("permission_denied")
        c = self.config()
        blocked = [x for x in self.get("check_permissions").get("denied", []) if self.concerns_job(x, c)]
        about_output = [x for x in blocked if c.get("output_uri", "-") in x]
        if about_output and len(about_output) == len(blocked) and self.count("permission") == 1:
            for place in self.allowed("output_uri"):
                if self.set("output_uri", place) and not any(place in x for x in self.get("check_permissions").get("denied", [])):
                    return
        raise HandOver("a permission is missing: " + (", ".join(blocked) or self.text))

    def fix_rejected(self) -> None:
        if self.job and self.job.get("status") == "Failed" and denied(self.text) and topic(self.text) != "rejected":
            return self.fix_permission()
        super().fix_rejected()

    def fix_package(self) -> None:
        """Add the package; else take an image that has it; else give up the setting that needs it."""
        c, offered = self.config(), self.once("list_training_images").get("packages_that_can_be_added", [])
        words = plain(self.text)
        named = re.search(r"No module named '?\"?([\w]+)", self.text)
        asked = plain(named[1]) if named else ""
        want = [p for p in offered if plain(p) in words and p not in c.get("extra_packages", [])] or [p for p in self.lacking(c) if p in offered]
        if asked and any(plain(p) == asked for p in want):
            want = [p for p in want if plain(p) == asked]
        self.blame("dependency_missing")
        if self.count("package") > 3:
            raise HandOver("packages stay missing: " + self.text)
        if want:
            self.set("extra_packages", [*c.get("extra_packages", []), *want])
            return
        having = {n for n, i in self.images().items() if any(len(plain(p)) > 3 and plain(p) in words for p in i["packages"]) and n != c.get("training_image")}
        if having and self.other_image(among=having):
            return
        needy = [k for k in self.settings_named(self.text) if k in self.suspects()]
        if not needy or not self.revert_named(needy):
            if self.repeats or not self.other_image():
                raise HandOver("a package is missing that cannot be added: " + self.text)

    def fix_image(self) -> None:
        self.suppose("image_incompatible")
        c, n = self.config(), self.count("image")
        extra = [k for k in ("attention", "optimizer") if k in self.suspects() and re.search(ALIASES[k], self.text, re.I)]
        if any(plain(p) in plain(self.text) for p in c.get("extra_packages", [])):
            extra += ["extra_packages"] * ("extra_packages" in self.suspects(("extra_packages",)))
        if n > 1 and extra and self.revert_named(extra):
            self.withdraw()                              # the binary did not fit; the setting only made it visible
            self.blame("image_incompatible")
            return
        known = self.driver_too_old(c) or re.search(r"(>=?|at least|upgrade).{0,12}\d+\.\d+", self.text)
        if n > (2 if known else 1) and self.repeats or n > 2 or not self.other_image():
            if n > 1 or not self.revert():
                self.withdraw()
                self.blame("code_error" if n > 1 and not self.driver_too_old(c) else "image_incompatible")
                raise HandOver("no other image can be used")
            self.blame("image_incompatible")

    def other_image(self, among=None) -> bool:
        """An image the driver supports and the text does not rule out: one that worked before, else the newest."""
        c = self.config()
        now = c.get("training_image")
        self.failed_images.add(now)
        most = version(self.host().get("driver_supports_cuda") or "99")[:2]
        need = [(lib.lower(), version(v)) for lib, v in re.findall(r"(torch|transformers|trl|python)\W{0,4}(?:to )?(?:version )?(?:at least |>=? ?)\W{0,2}v?(\d+\.\d+(?:\.\d+)?)", self.text, re.I)]
        fits = [n for n, i in self.images().items() if n not in self.failed_images and (among is None or n in among) and version(i["cuda"])[:2] <= most and all(version(i.get(lib, "0")) >= v for lib, v in need)]
        if not fits:
            return False
        used = {self.config(j).get("training_image") for j in self.earlier}
        return self.set("training_image", max(fits, key=lambda n: (n in used, version(self.images()[n]["torch"]), version(self.images()[n]["cuda"]))))

    def settings_named(self, text: str) -> list[str]:
        """Settings that a text speaks about: by their present value first, then by name or alias."""
        c, low = self.config(), text.lower()
        by_value = [k for k in ALIASES if isinstance(c.get(k), str) and len(c[k]) > 2 and re.search(rf"(?<![\w-]){re.escape(c[k].lower())}(?![\w-])", low)]
        by_name = [k for k, words in ALIASES.items() if k in c and k not in by_value and (k in low or re.search(words, text, re.I))]
        return by_value + by_name

    def fix_setting(self) -> None:
        """Give the named setting a value that text and tools allow: the most similar one, the usual one, or one the text suggests."""
        if self.no_bf16(self.config()):
            self.text += " bf16 is not supported on this GPU"
        named = self.settings_named(self.text)
        odd = self.suspects()
        named.sort(key=lambda k: k not in odd)           # one that differs from the usual comes first
        if self.count("setting") > 3 or not (named and self.revert_named(named, first=True)):
            return self.fix_code()

    def revert_named(self, names: list[str], first: bool = False) -> bool:
        changed = False
        for k in names:
            now, usual = self.config().get(k), self.suspects((k,)).get(k)
            choice = None
            if isinstance(now, str) and k in ("optimizer", "lr_scheduler", "attention", "precision", "tokenizer"):
                can = [v for v in self.allowed(k) if v != now and not (v == "bf16" and self.no_bf16({**self.config(), "precision": v}))]
                told = [v for v in can if re.search(rf"(?<![\w-]){re.escape(v)}(?![\w-])", self.text)]
                alike = [v for v in told if SequenceMatcher(None, v, now).ratio() > 0.6]
                unknown_name = bool(re.search(r"not a valid|unknown|unrecogni|one of|invalid", self.text, re.I)) and now not in USUAL.values()
                if k != "precision" and unknown_name and alike:
                    choice = max(alike, key=lambda v: SequenceMatcher(None, v, now).ratio())
                elif usual in can or usual and not can:
                    choice = usual
                elif told or can:
                    choice = (told or can)[0]
            elif k == "max_length":
                continue                                 # length defines the task and has its own check
            else:
                choice = usual if usual is not None else COUNTS.get(k)
            if choice is not None and self.set(k, choice):
                self.suppose(CAUSE_OF[k] if k in ("tokenizer", "training_image") else "setting_invalid")
                changed = True
                if first:
                    break
        return changed

    def fix_tokens(self) -> None:
        """An index beyond a table: token ids against the vocabulary, or positions against the longest sequence."""
        c = self.config()
        facts = self.get("inspect_model") if "tokenizer" in c else {}
        fits = facts.get("tokenizer_size", 0) <= facts.get("vocab_size", math.inf)
        if fits and c["max_length"] > facts.get("max_positions", math.inf):
            return self.fix_length()
        n = self.count("tokens")
        if n <= 2 and (not fits or c.get("tokenizer") != self.family(c)):
            self.blame("tokenizer_mismatch")
            for t in dict.fromkeys([self.family(c), *self.allowed("tokenizer")]):
                if self.set("tokenizer", t):
                    facts = self.get("inspect_model")
                    if facts.get("tokenizer_size", 0) <= facts.get("vocab_size", math.inf):
                        return
            raise HandOver("no tokenizer fits the model")
        if n == 1 and c.get("cuda_launch_blocking") == 0 and "assert" in self.text:
            self.set("cuda_launch_blocking", 1)          # makes the GPU name the operation that fails
        self.fix_code()

    def fix_length(self) -> None:
        c = self.config()
        facts = self.get("inspect_model") if "tokenizer" in c else {}
        limits = [int(x) for x in re.findall(r"\b\d{3,5}\b", self.text) if 64 <= int(x) < c["max_length"]]
        most = facts.get("max_positions", math.inf)
        if c["max_length"] > most:
            limits = [most]
        earlier = self.suspects(("max_length",))
        if self.count("length") > 2 or not (limits or earlier):
            return self.fix_tokens() if facts.get("tokenizer_size", 0) > facts.get("vocab_size", math.inf) else self.fix_code()
        self.blame("sequence_too_long")
        self.set("max_length", earlier.get("max_length") if earlier and earlier["max_length"] <= most else max(limits))

    def fix_format(self) -> None:
        """What another program or other settings wrote cannot be continued. The run is short, so start again."""
        self.suppose("checkpoint_format")
        if self.count("format") > 1:
            return self.fix_code()
        self.start_over()

    def fix_incompatible(self) -> None:
        super().fix_incompatible()
        if self.seen.get("incompatible", 0) > 3:
            raise HandOver("the weights never fit the model")
        self.count("incompatible")

    def fix_checkpoint(self) -> None:
        if self.count("checkpoint") > 2:
            raise HandOver("checkpoints stay unusable")
        super().fix_checkpoint()

    def fix_files(self) -> None:
        """Damaged files of the base model are shared; replacing them is not ours to do. One retry if they look whole."""
        c = self.config()
        whole = (self.get("inspect_model") if "tokenizer" in c else {}).get("files_ok", True)
        self.blame("model_files_damaged")
        if not whole or self.count("files") > 1:
            raise HandOver("files of the base model are damaged")
        if self.progress.get("resumed_from"):
            self.pick_checkpoint()

    def fix_loader(self) -> None:
        if self.data_fault(self.config()["train_uri"]):
            return                                       # bad records; the audit removes them
        self.blame("data_loader_failed")
        if re.search(r"num_workers ?> ?0", self.text) and self.set("dataloader_workers", 2):
            return
        if self.count("loader") > 2 or not self.set("dataloader_workers", 0) and self.repeats:
            raise HandOver("loading data fails even without worker processes")

    def fix_bad_data(self) -> None:
        if not self.data_fault(self.config()["train_uri"]):
            return self.fix_code()

    def fix_hang(self) -> None:
        """One new attempt, without data workers, the usual reason for a deadlock; then without the other differences."""
        workers, again = self.config()["dataloader_workers"], self.seen.get("hang", 0)
        if again and not workers and self.revert_silently():
            self.deaths.clear()                          # a changed job may stop at the same step only by chance
        elif again > 2 or again and not workers:
            self.blame("training_hang")
            raise HandOver("the job hangs again without a visible reason")
        super().fix_hang()
        if workers and "data_loading_slow" not in self.causes:
            self.change(dataloader_workers=0)

    def revert_silently(self, names=None) -> bool:
        """Take back differences without naming a further cause."""
        return any([self.set(k, v) for k, v in self.suspects(names).items()])

    def fix_slow(self) -> None:
        super().fix_slow()
        if "compute_slow" in self.causes:
            self.revert_silently()

    def fix_nan(self) -> None:
        """With a sane rate and clean data, the start or the number format is at fault."""
        c = self.config()
        self.progress = self.get("get_training_progress")
        n = self.count("nan")
        sane = SANE_LR[0] <= c["learning_rate"] <= SANE_LR[1]
        first = self.first_bad_step()
        inherited = self.progress.get("resumed_from") and (first is None or first - self.start_step() <= 2 * c["logging_steps"])
        if sane and not self.data_fault(c["train_uri"]) and "attention" in c:
            if n > 3:
                raise HandOver("the loss stays non-finite after every repair")
            if inherited and n == 1 and not self.suspects(("attention", "precision")):
                self.blame("checkpoint_poisoned")
                self.pick_checkpoint()
            else:
                self.blame("precision_unstable")
                self.steady_numbers(c, n)
                self.start_over()
        elif sane:                                       # older interface or bad data: the earlier rules know these
            self.seen["nan"] -= 1
            return super().fix_nan()
        if not c["stop_on_nonfinite"]:
            self.change(stop_on_nonfinite=1)

    def steady_numbers(self, c: dict, n: int) -> None:
        """First the unusual attention code or clipping, then a format with a larger range."""
        if n == 1 and any([self.set(k, v) for k, v in self.suspects(("attention", "max_grad_norm")).items()]):
            return
        wide = "bf16" if c["precision"] == "fp16" and self.host().get("device") and not self.no_bf16({**c, "precision": "bf16"}) else "fp32"
        if c["precision"] == wide and not self.revert(("optimizer", "lr_scheduler", "training_image")):
            raise HandOver("the loss overflows in every number format")
        self.set("precision", wide)
        now = self.config()
        if self.gpu_need(now) > self.fit * self.gpu_gb():
            self.make_fit(now, now["batch_size"])

    def first_bad_step(self) -> int | None:
        points = [p for p in self.get("get_training_metrics", last=100).get("points", []) if "train_loss" in p]
        return next((p["step"] for p in points if not math.isfinite(number(p["train_loss"]))), None)

    def fix_bad_loss(self) -> None:
        """A run that learns badly: rate and data first (audit), then settings that change learning, then the start."""
        c = self.config()
        if SANE_LR[0] <= c["learning_rate"] <= SANE_LR[1] and not self.data_fault(c["train_uri"]) and self.suspects(LEARNING) and not self.seen.get("bad_loss"):
            self.progress = self.get("get_training_progress")
            if self.revert(LEARNING):
                self.count("bad_loss")
                self.start_over()
                return
        super().fix_bad_loss()

    def fix_code(self) -> None:
        """No option left by text. Take back differences once, try once more, then it is the code."""
        n = self.count("code")
        odd = {*self.suspects(), *(k for k, v in COUNTS.items() if self.config().get(k) != v)}
        if n == 1 and self.revert_named([k for k in self.settings_named(self.text) if k in odd], first=True) or n == 1 and (self.revert(self.open_suspects()) or self.doubt_checkpoint()):
            return
        if n == 1:
            self.revert_silently()                       # unlikely to matter, but this attempt may be the only one
        self.suppose("code_error")
        if n > 1:
            raise HandOver("the same error after a new attempt: " + self.text)

    def doubt_checkpoint(self) -> bool:
        """An earlier job ran with the same settings, and this one fails at its first steps: what is new is the checkpoint."""
        if self.steps_done() > 10 or not self.earlier or self.from_zero or self.seen.get("doubt"):
            return False
        stored = [k for k in self.get("list_checkpoints").get("checkpoints", []) if k["present"]]
        if not stored:
            return False
        self.count("doubt")
        models = [self.config(j).get("model") for j in self.earlier[-1:]]
        if models and models[0] != self.config()["model"]:
            self.suppose("checkpoint_incompatible")
            self.set("model", models[0])
        elif not (self.get("verify_checkpoint", step=stored[0]["step"]).get("hashes_ok")):
            self.suppose("checkpoint_corrupt")
            self.pick_checkpoint()
        else:
            self.suppose("checkpoint_format")
            self.start_over()
        return True

    def fix_unknown(self) -> None:
        """No text and no fact. One attempt more; the same place again means the code, another place means chance."""
        n, step = self.count("unknown"), max(self.start_step(), self.progress.get("last_step", 0))
        self.deaths.append(step)
        moved = len(self.deaths) > 1 and abs(self.deaths[-1] - self.deaths[-2]) > 2 * self.config()["logging_steps"]
        if n > 3 or n > 1 and not moved:
            self.blame("process_killed" if moved else "code_error")
            raise HandOver("unexplained failure: " + (self.job["failure_reason"] or self.text))
        if n == 1 and (self.revert(self.open_suspects()) or self.doubt_checkpoint()):
            return
        if n == 1 and not self.steps_done():
            self.revert_silently()
        self.suppose("process_killed")

    # --- the next request, before it is paid for ---
    def explain(self, cause: str) -> None:
        """A fault found by checking also explains a failure that had no explanation."""
        if self.sign and self.sign[0] == "unknown":
            self.withdraw()
        self.blame(cause)

    def audit(self) -> None:
        """Faults that the present failure may hide. A job that trained with the same settings acquits them."""
        super_audit = super().audit
        c = self.config()
        if "training_image" not in c:
            return super_audit()
        trained = self.progress.get("last_step", 0) > self.start_step()
        self.text = ""
        if not trained:
            if self.driver_too_old(c):
                self.explain("image_incompatible")
                if not self.other_image():
                    raise HandOver("every image is too new for the driver")
            if missing := self.lacking(self.config()):
                self.explain("dependency_missing")
                self.set("extra_packages", [*c["extra_packages"], *missing])
            if self.no_bf16(self.config()):
                self.explain("setting_invalid")
                self.set("precision", "fp16")
        if (change := self.drift(self.config())) and "model" not in change:
            self.change(**change)
        facts = self.get("inspect_model") if not trained else {}
        if facts.get("tokenizer_size", 0) > facts.get("vocab_size", math.inf):
            self.fix_tokens()
        if self.config()["max_length"] > facts.get("max_positions", math.inf):
            self.explain("sequence_too_long")
            self.set("max_length", facts["max_positions"])
        c = self.config()
        if not (self.peak and self.gpu_need(c) <= self.peak[0]) and self.gpu_need(c) > 1.02 * self.gpu_gb():
            self.explain("gpu_out_of_memory")
            if not self.make_fit(c, c["batch_size"]):
                raise HandOver("not even one example fits")
        saves = c["max_steps"] // c["save_steps"]
        if self.disk_need(c, min(saves, c["save_total_limit"])) > c["volume_gb"]:
            self.explain("disk_full")
            self.make_room(c)
        super_audit()
