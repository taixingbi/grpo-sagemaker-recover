"""Baseline 2: a deterministic rule policy written from the public scenarios and tool definitions only.

Loop: watch the job until it ends or a silent fault is confirmed; name the cause from several evidence sources; fix
it; check the rest of the next request for faults that are still hidden; restart. A run counts as good only when it
completed and its losses match the healthy reference. Every retry is bounded, and what cannot be fixed is handed over.
"""
from __future__ import annotations

import math
from difflib import SequenceMatcher
from statistics import median

REFERENCE_BATCH = 8         # batch at which the reference step time holds; time grows with batch x accumulation
DEFAULT_LR = 5e-5           # usual fine-tuning rate, used when no earlier job shows a sane one
SANE_LR = (3e-6, 3e-3)      # outside this range the rate itself is taken as the fault
LOSS_MARGIN = 0.3           # median training loss above the reference that counts as wrong
EVAL_MARGIN = 0.02
SLOW = 1.8                  # step time relative to the expected one
LIVE = ("InProgress", "Stopping")
CHANGES = ("update_training_configuration", "reduce_batch_size", "select_valid_checkpoint", "correct_data_configuration")
DENIED = ("accessdenied", "access denied", "not authorized", "unauthorized", "permission", "forbidden", "403")

FAILURE_WORDS = (           # first match wins
    ("incompatible", ("size mismatch", "state_dict", "incompatible")),
    ("gpu_memory", ("outofmemoryerror", "cuda out of memory")),
    ("checkpoint", ("checkpoint",)),
    ("nan", ("non-finite", "floatingpoint")),
    ("killed", ("exit code: 137", "sigkill", "exit code: -9", "cannot allocate memory", "memoryerror", "dataloader worker")),
    ("rejected", ("nosuchkey", "no such file", "filenotfound", "no s3 objects", "404")),
    ("bad_data", ("load_inputs", "json", "valueerror", "keyerror")),
)


class HandOver(Exception):
    """Nothing more can be done with the tools."""


def number(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def curve(table: dict, step: int) -> float:
    """Reference loss at a step, linear between known points."""
    points = sorted((int(k), v) for k, v in table.items())
    if step <= points[0][0]:
        return points[0][1]
    for (a, x), (b, y) in zip(points, points[1:]):
        if step <= b:
            return x + (y - x) * (step - a) / (b - a)
    return points[-1][1]


def denied(text: str) -> bool:
    return any(w in text.lower() for w in DENIED)


def policy(obs: dict, call) -> None:
    incident = Incident(obs, call)
    try:
        incident.run()
    except HandOver as e:
        call("escalate_to_human", root_causes=incident.causes, reason=str(e))


class Incident:
    def __init__(self, obs: dict, call) -> None:
        self.raw, self.ref, self.job = call, obs["healthy_reference"], obs["job"]
        self.error = obs["last_submission_error"] or ""
        self.earlier, self.jobs_left = obs["earlier_jobs"], obs["limits"]["max_new_jobs"]
        self.causes: list[str] = []
        self.seen: dict[str, int] = {}     # how often each symptom occurred
        self.deaths: list[int] = []        # last steps of killed or hung jobs
        self.own_job = False               # the current job was started here
        self.data: dict[str, dict] = {}    # inspected locations
        self.job_config: dict[str, dict] = {}
        self.next_config: dict | None = None
        self.calls = 0

    # --- small helpers ---
    def call(self, tool: str, **args) -> dict:
        r = self.raw(tool, **args)
        self.calls += 1
        if tool in CHANGES:
            self.next_config = None
        if not r["ok"] and denied(r.get("error", "")):
            self.blame("permission_denied")
            raise HandOver(r["error"])
        return r
    def get(self, tool: str, **args) -> dict:
        return self.call(tool, **args).get("result") or {}
    def blame(self, cause: str) -> None:
        self.causes += [cause] * (cause not in self.causes)
    def count(self, symptom: str) -> int:
        self.seen[symptom] = self.seen.get(symptom, 0) + 1
        return self.seen[symptom]
    def change(self, **changes) -> None:
        self.call("update_training_configuration", changes=changes)
    def config(self, job: str | None = None) -> dict:
        if job:
            self.job_config[job] = self.job_config.get(job) or self.get("get_training_configuration", job_name=job)
            return self.job_config[job]
        self.next_config = self.next_config or self.get("get_training_configuration")
        return self.next_config
    def step_time(self, c: dict) -> float:
        return self.ref["seconds_per_step"] * c["batch_size"] * c["gradient_accumulation_steps"] / REFERENCE_BATCH
    def start_over(self) -> None:
        self.call("select_valid_checkpoint", step=0)
    def dataset(self, uri: str) -> dict:
        self.data[uri] = self.data.get(uri) or self.get("inspect_dataset", uri=uri)
        return self.data[uri]

    # --- main loop ---
    def run(self) -> None:
        while True:
            symptom = self.watch() if self.job else "rejected"
            if lost := bool(self.job) and self.lost_checkpoints():
                self.blame("checkpoint_missing")
            if symptom == "completed":
                self.call("close_incident", root_causes=self.causes, resolution="recovered" if self.causes or self.own_job else "healthy")
                return
            if self.job and self.job["status"] in LIVE:
                self.stop()
            getattr(self, "fix_" + symptom)()
            if lost and symptom in ("gpu_memory", "timeout", "killed", "hang", "slow"):
                self.pick_checkpoint()
            self.restart()
    def stop(self) -> None:
        self.call("stop_training_job")
        for _ in range(4):
            self.job = self.get("continue_monitoring", minutes=5)
            if self.job.get("status") not in LIVE:
                return
        raise HandOver("the job does not stop")
    def restart(self) -> None:
        self.audit()
        if self.jobs_left <= 0:
            raise HandOver("no jobs left")
        r = self.call("restart_training_job")
        self.jobs_left -= 1
        self.own_job = True
        self.error = "" if r["ok"] else r["error"]
        self.job = self.get("continue_monitoring", minutes=8) if r["ok"] else None   # provisioning takes 6 to 10 minutes

    # --- observation ---
    def watch(self) -> str:
        """Follow the job. Returns 'completed' or the symptom to fix."""
        c = self.config(self.job["job_name"]) or self.config()
        slow = bad = 0
        while self.job["status"] in LIVE:
            if self.calls > 52:                          # too few calls left to look closer or to try again
                self.job = self.get("continue_monitoring", minutes=60)
                if self.calls > 56:
                    raise HandOver("no result within the allowed number of calls")
                continue
            if self.job["secondary_status"] == "Training":
                wait = 3 if self.calls < 35 else 10      # keep calls for later jobs
                p = self.get("get_training_progress")
                quiet, pace = p.get("seconds_since_last_log"), p.get("seconds_per_step_recent")
                if p["status"] in LIVE:
                    limit = max(240, 25 * self.step_time(c) * c["logging_steps"] / 10, 25 * (pace or 0))
                    if quiet and quiet > (900 if p["last_step"] >= p["max_steps"] else limit):
                        return "hang"
                    loss = self.loss_state()
                    slow = slow + 1 if self.too_slow(pace, c) and self.worth_stopping(p, pace, c) else 0
                    bad = bad + 1 if loss == "bad" else 0
                    if slow >= 2 or bad >= 2 or loss == "nan":    # one odd reading is not a fault
                        return "slow" if slow >= 2 else "nan" if loss == "nan" else "bad_loss"
                    if slow or bad:
                        wait = 2
            elif self.job["seconds_since_creation"] > 5400:
                raise HandOver("the job never starts")
            else:
                wait = 4
            self.job = self.get("continue_monitoring", minutes=wait)
        return self.ending(c)
    def too_slow(self, pace: float | None, c: dict) -> bool:
        """The logged pace includes the time for saving checkpoints."""
        saving = self.ref["checkpoint_seconds"] / (c["logging_steps"] if c["save_steps"] < 50 else c["save_steps"])
        return bool(pace) and pace > SLOW * self.step_time(c) + saving
    def worth_stopping(self, p: dict, pace: float, c: dict) -> bool:
        """After two slow attempts accept a slow run that can still finish in time."""
        return self.seen.get("slow", 0) < 2 or (p["max_steps"] - p["last_step"]) * pace > c["max_runtime_seconds"]
    def loss_state(self) -> str:
        points = [(p["step"], number(p["train_loss"])) for p in self.get("get_training_metrics", last=12).get("points", []) if "train_loss" in p]
        if points and sum(not math.isfinite(v) for _, v in points[-3:]) >= min(2, len(points)):
            return "nan"
        recent = [v - curve(self.ref["train_loss"], s) for s, v in points[-9:] if math.isfinite(v)]
        return "bad" if len(recent) >= 5 and median(recent) > LOSS_MARGIN else "ok"
    def ending(self, c: dict) -> str:
        self.progress = self.get("get_training_progress")
        if self.job["status"] == "Completed":
            return self.check_result(c)
        return self.classify(f"{self.job['failure_reason']} {self.job['secondary_status']}", c)
    def classify(self, text: str, c: dict, logs: bool = False) -> str:
        """Name the symptom of a job that has ended."""
        low, p = text.lower(), self.progress
        self.reason = text
        if denied(text):
            return "rejected"
        if "MaxRuntimeExceeded" in text:
            pace = p.get("seconds_per_step_recent")
            if (p.get("seconds_since_last_log") or 0) > 240:
                return "hang"
            return "slow" if self.too_slow(pace, c) else "timeout"
        for symptom, words in FAILURE_WORDS:
            if any(w in low for w in words):
                return symptom
        if not logs:                                     # the reason says nothing; the last log lines may
            lines = self.get("get_cloudwatch_logs", limit=4).get("lines", [])
            return self.classify(" ".join(x["message"] for x in lines if any(w in x["message"].lower() for w in ("error", "fail", "denied", "killed"))), c, logs=True)
        return "unknown"
    def check_result(self, c: dict) -> str:
        """A completed job is good only if all steps, the artifact and the losses are right."""
        artifact = self.job.get("model_artifact") or {}
        if not artifact.get("hashes_ok", True) or artifact.get("step", c["max_steps"]) < c["max_steps"]:
            return "unknown"
        points = self.get("get_training_metrics", last=3).get("points", [])
        final = [number(p["eval_loss"]) for p in points if "eval_loss" in p]
        known = c["max_steps"] <= max(map(int, self.ref["eval_loss"]))
        if final and not math.isfinite(final[-1]):
            return "nan"
        if final and known and final[-1] > curve(self.ref["eval_loss"], c["max_steps"]) + EVAL_MARGIN:
            return "bad_loss"
        return "completed" if self.loss_state() == "ok" else "bad_loss"
    def lost_checkpoints(self) -> bool:
        """The job began at step 0 although an earlier job had got far enough to save."""
        if self.own_job or not self.earlier or not self.get("get_cloudwatch_logs", contains="fresh_start").get("lines"):
            return False
        before = self.get("get_training_progress", job_name=self.earlier[-1]).get("last_step") or 0
        return before > self.config(self.earlier[-1]).get("save_steps", 50)
    def memory(self) -> list[float]:
        """Host memory during training, without the first minute of loading."""
        busy = self.get("get_resource_utilization").get("MemoryUtilization", [])
        return [v for _, v in busy if v > self.ref["host_memory_utilization"] - 5]

    # --- fixes, one per symptom ---
    def fix_rejected(self) -> None:
        """S3 errors name a missing object and a missing permission in one sentence; looking at the data decides."""
        text, uri = self.error or self.reason, self.config()["train_uri"]
        if self.dataset(uri).get("objects"):
            if denied(text):
                self.blame("permission_denied")
            if denied(text) or self.count("rejected") > 1 or "LimitExceeded" in text:
                raise HandOver("request rejected: " + text)
            return
        self.blame("data_path_invalid")
        self.use_other_data(uri)
    def use_other_data(self, uri: str, clean: bool = False) -> None:
        """Move to the location most like the intended one that holds complete, sensible data."""
        good = [u for u in self.dataset(uri).get("known_locations", []) if u != uri and self.sensible(self.dataset(u))]
        if clean:
            good = [u for u in good if not self.data[u]["unusable_rows"] and self.data[u]["rows"] >= self.data[uri]["rows"]]
        if not good:
            raise HandOver(f"no usable data location to replace {uri}")
        most = max(self.data[u]["rows"] for u in good)
        good = [u for u in good if self.data[u]["rows"] >= 0.9 * most]
        used = {self.config(j).get("train_uri") for j in self.earlier}
        self.call("correct_data_configuration", uri=max(good, key=lambda u: (u in used, SequenceMatcher(None, u, uri).ratio(), u)))
    @staticmethod
    def sensible(d: dict) -> bool:
        """Data exists, mostly parses, and the answers share words with their questions."""
        return bool(d.get("objects") and d.get("rows")) and d["unusable_rows"] <= 0.1 * d["rows"] \
            and (d.get("mean_prompt_completion_word_overlap") or 0) >= 0.1 and (d.get("mean_completion_words") or 0) >= 5
    def fix_bad_data(self) -> None:
        uri = self.config()["train_uri"]
        if not self.dataset(uri).get("unusable_rows") and self.count("bad_data") > 1:
            raise HandOver("loading fails although the data looks usable")
    def fix_gpu_memory(self) -> None:
        self.blame("gpu_out_of_memory")
        batch = self.config()["batch_size"]
        if batch == 1:
            raise HandOver("a single example does not fit")
        ceiling = max(1, min(batch // 2, REFERENCE_BATCH))
        self.call("reduce_batch_size", batch_size=max(b for b in range(1, ceiling + 1) if batch % b == 0))
    def fix_timeout(self) -> None:
        self.blame("runtime_limit_too_short")
        c = self.config()
        if c["max_runtime_seconds"] >= 3600 and self.count("timeout") > 2:
            raise HandOver("does not finish within the longest allowed runtime")
        self.change(max_runtime_seconds=min(3600, 2 * c["max_runtime_seconds"]))
    def fix_killed(self) -> None:
        """Exit 137: kill from outside, too much memory at once, or memory that grows with every step."""
        c, memory = self.config(), self.memory()
        steps = max(0, self.progress["last_step"] - self.start_step())
        level = self.ref["host_memory_utilization"]
        growth = memory[-1] - memory[0] if len(memory) > 1 else 0
        steady_growth = len(memory) >= 3 and growth > 6 and all(b >= a - 1 for a, b in zip(memory, memory[1:])) and memory[-1] - memory[len(memory) // 2] > 2
        early = steps * self.step_time(c) < 75
        if steady_growth or growth > 15 and not early:
            cause = "host_memory_leak"
        elif c["dataloader_workers"] > 0 and (early or memory and max(memory) > level + 25):
            cause = "host_out_of_memory"
        elif memory and memory[-1] > level + (25 if c["dataloader_workers"] else 8) or "host_memory_leak" in self.causes:
            cause = "host_memory_leak"
        else:
            cause = "process_killed"
        if cause != "process_killed" and "process_killed" in self.causes and self.seen.get("process_killed") == 1:
            self.causes.remove("process_killed")     # the second death shows what the first one was
        self.blame(cause)
        times = self.count(cause)
        if cause == "host_out_of_memory":
            self.change(dataloader_workers=min(2, c["dataloader_workers"] // 2))
        else:
            if cause == "host_memory_leak" and times > 1 and c["dataloader_workers"]:
                self.change(dataloader_workers=0)
            self.keep_progress(c, steps)
    def start_step(self) -> int:
        return int((self.progress.get("resumed_from") or "checkpoint-0").rsplit("-", 1)[-1])
    def keep_progress(self, c: dict, steps: int) -> None:
        """Jobs that die again and again must save often enough to move forward."""
        self.deaths.append(self.progress["last_step"])
        if len(self.deaths) >= 3 and max(self.deaths[-3:]) - min(self.deaths[-3:]) <= 20:
            raise HandOver("the job dies at the same step every time")
        if 0 < steps < c["save_steps"] and c["save_steps"] > 20:
            self.change(save_steps=max(20, steps // 4))
    def fix_hang(self) -> None:
        self.blame("training_hang")
        self.progress = self.get("get_training_progress")
        c = self.config()
        if self.count("hang") > 1 and c["dataloader_workers"]:
            self.change(dataloader_workers=0)        # stuck workers are the usual reason for repeated hangs
        self.keep_progress(c, max(0, self.progress["last_step"] - self.start_step()))
    def fix_slow(self) -> None:
        """A busy GPU means slow compute; an idle one waits for data."""
        c, usage = self.config(), self.get("get_resource_utilization")
        loaded = [t for t, v in usage.get("GPUMemoryUtilization", []) if v > 10]
        gpu = [v for t, v in usage.get("GPUUtilization", []) if t in loaded]
        waiting = gpu and max(gpu[-6:]) < 0.75 * self.ref["gpu_utilization"]
        self.blame("data_loading_slow" if waiting else "compute_slow")
        if self.count("slow") > 3:
            raise HandOver("the job stays slow after every fix")
        if waiting:
            ceiling = 1 if "host_out_of_memory" in self.causes else 8
            self.change(dataloader_workers=min(ceiling, max(2, 2 * c["dataloader_workers"])))
        if self.seen["slow"] > 1:
            self.change(max_runtime_seconds=3600)
    def fix_checkpoint(self) -> None:
        present = [k for k in self.get("list_checkpoints").get("checkpoints", []) if k["present"]]
        self.blame("checkpoint_corrupt" if present else "checkpoint_missing")
        self.pick_checkpoint()
    def pick_checkpoint(self, checks: int = 6) -> None:
        """Start from the newest checkpoint that is whole, finite and fits the model; from step 0 if there is none."""
        width = None
        for k in self.get("list_checkpoints").get("checkpoints", []):
            for restore in (False, True):
                if checks <= 0 or not k["older_versions" if restore else "present"]:
                    continue
                if restore:
                    self.call("restore_checkpoint", step=k["step"])
                v = self.get("verify_checkpoint", step=k["step"])
                checks -= 1
                width = width or v.get("embedding_width")
                whole = v.get("hashes_ok") and v.get("weights_finite") and v.get("embedding_width") == width
                if whole and self.call("select_valid_checkpoint", step=k["step"])["ok"]:
                    return
        self.start_over()
    def fix_incompatible(self) -> None:
        """Go back to the model the checkpoints were made with if an earlier job shows it; else start afresh."""
        self.blame("checkpoint_incompatible")
        now = self.config()["model"]
        models = [m for m in (self.config(j).get("model") for j in reversed(self.earlier)) if m and m != now]
        if models and self.count("incompatible") == 1:
            self.change(model=models[0])
        else:
            self.start_over()
    def sane_rate(self) -> float:
        rates = [self.config(j).get("learning_rate", 0) for j in reversed(self.earlier)]
        return next((r for r in rates if 1e-5 <= r <= 3e-4), DEFAULT_LR)
    def fix_nan(self) -> None:
        self.progress = self.get("get_training_progress")
        c, times = self.config(), self.count("nan")
        if not SANE_LR[0] <= c["learning_rate"] <= SANE_LR[1]:
            return                                   # the audit repairs the rate and starts again from step 0
        if self.progress.get("resumed_from"):
            self.blame("checkpoint_poisoned")
            rates = [self.config(j).get("learning_rate", c["learning_rate"]) for j in self.earlier]
            if times > 1 or any(r > SANE_LR[1] for r in rates):
                self.start_over()
            else:
                self.pick_checkpoint()
        elif not self.data_fault(c["train_uri"]):
            if times > 2:
                raise HandOver("loss stays non-finite with sane settings")
            self.blame("learning_rate_wrong")
            self.change(learning_rate=min(c["learning_rate"], DEFAULT_LR) / times, max_grad_norm=1.0)
            self.start_over()
        if not c["stop_on_nonfinite"]:
            self.change(stop_on_nonfinite=1)
    def fix_bad_loss(self) -> None:
        self.progress = self.get("get_training_progress")
        c, times = self.config(), self.count("bad_loss")
        if not SANE_LR[0] <= c["learning_rate"] <= SANE_LR[1] or self.data_fault(c["train_uri"]):
            return                                   # repaired by the audit
        if times > 2:
            raise HandOver("the loss stays wrong and no cause is visible")
        if self.progress.get("resumed_from"):
            self.blame("checkpoint_poisoned")
        elif c["learning_rate"] != self.sane_rate():
            self.blame("learning_rate_wrong")
            self.change(learning_rate=self.sane_rate())
        else:
            raise HandOver("the loss is wrong although data, settings and start are normal")
        self.start_over()
    def fix_unknown(self) -> None:
        if self.count("unknown") > 1:
            raise HandOver("unexplained failure: " + self.job["failure_reason"])
        self.blame("process_killed")                 # platform error or a stop from outside: one more attempt

    # --- check the next request before paying for it ---
    def data_fault(self, uri: str) -> str | None:
        d = self.dataset(uri)
        if not d.get("objects"):
            return "data_path_invalid"
        if d.get("unusable_rows"):
            return "data_malformed"
        return None if self.sensible(d) else "data_content_wrong"
    def audit(self) -> None:
        """Repair faults in the next request that the current symptom may hide."""
        for _ in range(3):
            uri = self.config()["train_uri"]
            fault = self.data_fault(uri)
            if not fault:
                break
            self.blame(fault)
            d = self.dataset(uri)
            if fault == "data_malformed" and d["unusable_rows"] <= 0.02 * d["rows"]:
                self.call("correct_data_configuration", exclude_invalid=True)
            else:
                self.use_other_data(uri, clean=fault == "data_malformed")
            if fault == "data_content_wrong":        # what was learned from wrong data must go
                self.start_over()
        c = self.config()
        if not SANE_LR[0] <= c["learning_rate"] <= SANE_LR[1]:
            self.blame("learning_rate_wrong")
            self.change(learning_rate=self.sane_rate())
            self.start_over()
        healthy = c["max_steps"] * self.step_time(c) + c["max_steps"] / c["save_steps"] * self.ref["checkpoint_seconds"]
        if healthy > c["max_runtime_seconds"]:
            self.blame("runtime_limit_too_short")
        if 1.4 * healthy + 120 > c["max_runtime_seconds"] and c["max_runtime_seconds"] < 3600:
            self.change(max_runtime_seconds=min(3600, int(1.6 * healthy) + 300))
