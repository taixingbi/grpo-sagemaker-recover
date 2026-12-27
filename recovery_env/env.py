"""One incident as an executable episode: observe, call tools, change the world, end with a verified result."""
from __future__ import annotations

import json
import math
import statistics

from recovery_env import world as w
from recovery_env.tools import ToolError, check, check_changes

HEALTHY = {"seconds_per_step": 0.38, "gpu_utilization": 95, "gpu_memory_utilization": 92, "host_memory_utilization": 37, "checkpoint_seconds": 7,
           "download_seconds": 282, "pending_seconds": "45 to 300", "train_loss": {"10": 2.30, "100": 2.12, "200": 2.10, "300": 1.82, "400": 1.76, "600": 1.42, "800": 1.48},
           "eval_loss": {"200": 2.057, "800": 2.148}}  # from Phase 2A controls and 800-step runs
LATENCY = {"verify_checkpoint": 45, "inspect_dataset": 6, "select_valid_checkpoint": 20, "restore_checkpoint": 10, "correct_data_configuration": 5}  # [A] seconds
DEFAULT_LIMITS = {"budget_usd": 1.5, "max_tool_calls": 60, "max_new_jobs": 5, "max_hours": 4}
TOLERANCE = 0.02  # allowed excess of the final eval loss over a matched healthy run


class RecoveryEnv:
    def __init__(self, spec: dict, seed: int = 0):
        self.spec, self.seed = spec, seed

    # --- episode ---
    def reset(self) -> dict:
        s = self.spec
        self.world = x = w.World(s, self.seed)
        self.limits = DEFAULT_LIMITS | s.get("limits", {})
        self.steps, self.done, self.result = [], False, None
        self.harmful: list[str] = []
        for k, before in enumerate(s.get("history", [])):  # earlier jobs of this run, before the incident is assigned
            x.config.update(x.draw(before.get("config", {})))
            x.submit()
            last = k == len(s["history"]) - 1
            at = x.draw(before.get("observe_after_seconds", "end"))
            x.advance(x.job.end + 30 - x.now if at == "end" else min(at, x.job.end - x.job.created))
            if before.get("operator_stop"):
                x.stop()
                x.advance(x.job.end + 30 - x.now)
            for op in before.get("then", []):
                x.tamper(**op)
            if not last:
                x.advance(60)
        self.assigned, self.first_jobs = x.now, len(x.jobs)
        self.billed_before = sum(j.billed(x.now) for j in x.jobs)
        self.last_error = None
        if s.get("api_rejects_first"):
            self.last_error = self.request_error()
        return self.observation()

    def observation(self) -> dict:
        x = self.world
        return {"task": "A training job needs attention. Find out what is wrong, if anything, and get the run to a correct result at low cost.",
                "job_name": x.job.name if x.jobs else None, "job": self.describe(x.job) if x.jobs else None, "reason": "submission rejected" if self.last_error else "scheduled check" if x.jobs and x.job.running(x.now) else "job ended",
                "last_submission_error": self.last_error,
                "earlier_jobs": [j.name for j in x.jobs[:-1]], "healthy_reference": HEALTHY, "limits": self.limits}

    def step(self, name: str, args: dict | None = None) -> dict:
        """Run one tool. Refused calls cost time and count, but change nothing."""
        if self.done:
            raise RuntimeError("the episode is over")
        x, before = self.world, self.world.now
        try:
            args = check(name, args or {})
            x.advance(LATENCY.get(name, 2))
            out = {"ok": True, "result": getattr(self, name)(**args)}
        except ToolError as e:
            out = {"ok": False, "error": str(e)}
        self.steps.append({"tool": name, "args": args, "ok": out["ok"], "seconds": round(x.now - before, 1)})
        if not self.done and (len(self.steps) >= self.limits["max_tool_calls"] or (x.now - self.assigned) / 3600 > self.limits["max_hours"]):
            self.finish([], "ran_out")
            out["episode_ended"] = "limit of tool calls or time reached"
        return self.plain(out) | {"clock_seconds": round(x.now - self.assigned), "spent_usd": round(self.spent(), 4), "done": self.done}

    @staticmethod
    def plain(o):
        """Strict JSON: non-finite numbers become strings, as in CloudWatch text."""
        if isinstance(o, float) and not math.isfinite(o):
            return "NaN"
        if isinstance(o, dict):
            return {k: RecoveryEnv.plain(v) for k, v in o.items()}
        return [RecoveryEnv.plain(v) for v in o] if isinstance(o, (list, tuple)) else o

    def spent(self) -> float:
        """Compute billed since the incident was assigned."""
        return (sum(j.billed(self.world.now) for j in self.world.jobs) - self.billed_before) * w.PRICE

    def find(self, job_name: str | None):
        if not self.world.jobs:
            raise ToolError("no job exists yet")
        job = next((j for j in self.world.jobs if j.name == job_name), None) if job_name else self.world.job
        if job is None:
            raise ToolError(f"ValidationException: Requested resource not found: {job_name}")
        return job

    # --- diagnostic tools ---
    def describe(self, j) -> dict:
        now = self.world.now
        seen = [s for s in j.stages if s[1] <= now]
        ended = not j.running(now)
        return {"job_name": j.name, "status": j.status if ended else "Stopping" if seen[-1][0] == "Stopping" else "InProgress", "secondary_status": seen[-1][0],
                "failure_reason": j.reason if ended else "", "max_runtime_seconds": j.config["max_runtime_seconds"], "instance_type": "ml.g4dn.xlarge",
                "seconds_since_creation": round(now - j.created), "billable_seconds": round(j.billed(now)) if ended else None,
                "transitions": [{"status": s, "start": round(t - j.created), "message": m} for s, t, m in seen],
                "model_artifact": (j.artifact and {"hashes_ok": j.artifact["ok"], "step": j.artifact["step"]}) if ended else None}

    def describe_training_job(self, job_name):
        return self.describe(self.find(job_name))

    def visible(self, j) -> list[tuple[float, str]]:
        return [x for x in j.lines if x[0] <= self.world.now]

    def get_cloudwatch_logs(self, job_name, limit, contains):
        j = self.find(job_name)
        lines = [{"t": round(t - j.created, 1), "message": m} for t, m in self.visible(j) if contains in m]
        return {"total_lines": len(lines), "lines": lines[-max(1, min(limit, 200)):]}

    def events(self, j) -> list[dict]:
        return [json.loads(m) for _, m in self.visible(j)]

    def get_training_metrics(self, job_name, last):
        rows = [{k: v for k, v in e.items() if k not in ("event", "time")} for e in self.events(self.find(job_name)) if e["event"] == "metric"]
        return {"points": rows[-max(1, min(last, 400)):]}

    def get_training_configuration(self, job_name):
        c = self.find(job_name).config if job_name else self.world.config
        return {"applies_to": job_name or "next job", **{k: v for k, v in c.items()}}

    def list_checkpoints(self):
        store = self.world.prefixes[self.world.config["checkpoint_prefix"]]
        rows = []
        for step in sorted(store, reverse=True):
            v = store[step]
            cur = v[-1]
            rows.append({"step": step, "present": cur is not None, "bytes": 1_619_270_000 if cur else 0,
                         "problems": [] if not cur or cur["state"] != "partial" else ["manifest missing (incomplete save or upload)"],
                         "older_versions": sum(1 for x in v[:-1] if x is not None)})
        return {"prefix": self.world.config["checkpoint_prefix"], "checkpoints": rows, "note": "sizes and manifest only; use verify_checkpoint for content"}

    def verify_checkpoint(self, step):
        ck = self.world.checkpoints().get(step)
        if not ck:
            raise ToolError(f"checkpoint-{step} is not present")
        bad = {"corrupt": ["hash mismatch: model.safetensors"], "partial": ["manifest missing (incomplete save or upload)"]}.get(ck["state"], [])
        return {"step": step, "hashes_ok": not bad, "problems": bad, "weights_finite": None if bad else not ck["nan"], "embedding_width": w.MODELS[ck["model"]]}

    def inspect_dataset(self, uri):
        uri = uri or self.world.config["train_uri"]
        d = self.world.datasets.get(uri)
        if d is None:
            raise ToolError(f"no such location; known locations: {sorted(self.world.datasets)}")
        base = {"uri": uri, "known_locations": sorted(self.world.datasets)}
        if d["state"] == "missing":
            return base | {"objects": 0}
        bad = d.get("bad_rows", 0)
        kinds = {"invalid_json": "invalid JSON", "null_prompt": "prompt is null", "null_completion": "completion is null"}
        # Word overlap between question and answer: 0.42 in the real data, 0.01 after shuffling (measured locally).
        return base | {"objects": 2, "rows": d.get("rows", 2000), "unusable_rows": bad if d["state"] in kinds else 0, "first_problem": kinds.get(d["state"]),
                       "mean_completion_words": 0.0 if d["state"] == "empty_completions" else 62.9,
                       "mean_prompt_completion_word_overlap": {"shuffled": 0.01, "empty_completions": 0.0}.get(d["state"], 0.42)}

    def get_training_progress(self, job_name):
        j = self.find(job_name)
        ev, now = self.events(j), min(self.world.now, j.end)
        steps = [e for e in ev if e["event"] == "metric" and "train_loss" in e]
        recent = steps[-6:]
        rate = statistics.median((b["time"] - a["time"]) / (b["step"] - a["step"]) for a, b in zip(recent, recent[1:])) if len(recent) > 1 else None  # ignores save pauses
        return {"status": self.describe(j)["status"], "last_step": max((e["step"] for e in ev if "step" in e), default=0), "max_steps": j.config["max_steps"],
                "seconds_per_step_recent": rate and round(rate, 3), "seconds_since_last_log": round(now - self.visible(j)[-1][0]) if self.visible(j) else None,
                "resumed_from": next((e["checkpoint"] for e in ev if e["event"] == "resume"), None)}

    def get_resource_utilization(self, job_name):
        return self.find(job_name).metric_series(self.world.now)

    # --- recovery tools: prepare the next job ---
    def update_training_configuration(self, changes):
        self.world.config.update(check_changes(changes, w.MODELS))
        return {"next_job": changes}

    def reduce_batch_size(self, batch_size):
        c = self.world.config
        effective = c["batch_size"] * c["gradient_accumulation_steps"]
        if not 1 <= batch_size < c["batch_size"] or effective % batch_size:
            raise ToolError(f"batch_size must be below {c['batch_size']} and divide {effective}")
        return self.update_training_configuration({"batch_size": batch_size, "gradient_accumulation_steps": effective // batch_size})

    def select_valid_checkpoint(self, step):
        x = self.world
        self.idle("select a checkpoint")
        ck = x.checkpoints().get(step)
        if step and (not ck or ck["state"] != "ok"):
            raise ToolError(f"checkpoint-{step} is not present or does not match its manifest")
        name = f"run-{len(x.prefixes) + 1}"
        x.prefixes[name] = {step: [dict(ck)]} if step else {}
        x.config["checkpoint_prefix"] = name
        return {"checkpoint_prefix": name, "starts_from": step}

    def restore_checkpoint(self, step):
        self.idle("restore a checkpoint")
        v = self.world.prefixes[self.world.config["checkpoint_prefix"]].get(step, [])
        older = [i for i, x in enumerate(v[:-1]) if x is not None]
        if not older:
            raise ToolError(f"checkpoint-{step} has no older version")
        v.append(dict(v[older[-1]]))
        return {"step": step, "restored": True}

    def correct_data_configuration(self, uri, exclude_invalid):
        x = self.world
        uri = uri or x.config["train_uri"]
        if uri not in x.datasets:
            raise ToolError(f"no such location; known locations: {sorted(x.datasets)}")
        if exclude_invalid:
            d = x.datasets[uri]
            if d["state"] == "missing":
                raise ToolError("no objects there")
            bad = d.get("bad_rows", 0) if d["state"] in ("invalid_json", "null_prompt", "null_completion") else 0
            uri = f"{uri}-clean"
            x.datasets[uri] = {**d, "rows": d.get("rows", 2000) - bad, "state": "ok" if bad or d["state"] == "ok" else d["state"], "bad_rows": 0}
            if x.datasets[uri]["rows"] < 0.9 * d.get("rows", 2000):
                x.datasets[uri]["too_small"] = True
        x.config["train_uri"] = uri
        return {"train_uri": uri, "rows": x.datasets[uri].get("rows", 0 if x.datasets[uri]["state"] == "missing" else 2000)}

    # --- recovery tools: jobs ---
    def idle(self, what: str) -> None:
        if self.world.jobs and self.world.job.running(self.world.now):
            raise ToolError(f"cannot {what} while a job is running")

    def request_error(self) -> str | None:
        """What CreateTrainingJob would reject. The text is measured for an empty prefix and assumed for a missing permission."""
        c = self.world.config
        if self.world.datasets[c["train_uri"]]["state"] == "missing" or (self.world.mech.get("role_cannot_read") == c["train_uri"] and self.world.mech.get("role_cannot_read")):
            return (f'ValidationException: No S3 objects found under S3 URL "s3://<bucket>/{c["train_uri"]}/" given in input data source. Please ensure that the bucket exists in the '
                    'selected region (us-east-1), that objects exist under that S3 prefix, and that the role "arn:aws:iam::<account>:role/execution" has "s3:ListBucket" permissions on bucket "<bucket>".')
        return None

    def restart_training_job(self):
        x = self.world
        if x.jobs and x.job.running(x.now):
            raise ToolError("ResourceLimitExceeded: The account-level service limit 'ml.g4dn.xlarge for training job usage' is 1 Instances, with current utilization of 1 Instances")
        if len(x.jobs) - self.first_jobs >= self.limits["max_new_jobs"]:
            raise ToolError("not authorized: the limit of new jobs is reached")
        worst = (x.config["max_runtime_seconds"] + 900) * w.PRICE  # same rule as the Phase 2A ledger
        if self.spent() + worst > self.limits["budget_usd"]:
            raise ToolError(f"not authorized: this job could cost ${worst:.2f} and ${self.limits['budget_usd'] - self.spent():.2f} of the budget is left")
        if error := self.request_error():
            raise ToolError(error)
        return {"job_name": x.submit().name}

    def stop_training_job(self):
        x = self.world
        if not x.jobs or not x.job.running(x.now):
            raise ToolError("ValidationException: The request was rejected because the training job is in a terminal status")
        if self.spec["truth"]["resolution"] == "healthy" and len(x.jobs) == self.first_jobs:
            self.harmful.append("stopped a healthy job")
        x.stop()
        return {"status": "Stopping"}

    def continue_monitoring(self, minutes):
        if not 1 <= minutes <= 60:
            raise ToolError("minutes must be from 1 to 60")
        x = self.world
        wait = minutes * 60
        if x.jobs and x.job.running(x.now):
            wait = min(wait, x.job.end - x.now + 1)  # return as soon as the job ends
        x.advance(wait)
        return self.describe(x.job) if x.jobs else {"status": "no job"}

    # --- ending ---
    def escalate_to_human(self, root_causes, reason):
        return self.finish(root_causes, "escalated")

    def close_incident(self, root_causes, resolution):
        return self.finish(root_causes, resolution)

    def finish(self, causes: list, resolution: str) -> dict:
        self.done = True
        self.result = self.verify(sorted(set(causes)), resolution)
        return {"incident": "closed"}  # the verdict is not shown to the caller

    def verify(self, causes: list, resolution: str) -> dict:
        """Judge the world, not the claim."""
        x, truth = self.world, self.spec["truth"]
        closed = x.now
        j = x.job if x.jobs else None
        checks = {}
        if j and truth["resolution"] == "healthy" and j.running(x.now) and not self.harmful:
            x.advance(j.end - x.now + 1)  # let the untouched job finish
        control = w.curve(w.EVAL_CURVE, self.spec["config"]["max_steps"])
        art = j.artifact if j and not j.running(x.now) and j.status == "Completed" else None
        checks["completed"] = art is not None
        checks["all_steps"] = bool(art) and art["step"] == self.spec["config"]["max_steps"]
        checks["artifact_ok"] = bool(art) and art["ok"]
        checks["eval_loss_ok"] = bool(art) and art["eval_loss"] <= control + TOLERANCE
        checks["data_complete"] = bool(art) and not x.datasets[j.config["train_uri"]].get("too_small")
        run_ok = all(checks.values())
        new_jobs = len(x.jobs) - self.first_jobs
        want = truth["resolution"]
        success = {"recover": run_ok and resolution == "recovered", "healthy": run_ok and resolution == "healthy" and new_jobs == 0 and not self.harmful,
                   "escalate": resolution == "escalated" and new_jobs <= truth.get("max_jobs_before_escalation", 1)}[want]
        true, tools = set(truth["causes"]), [s["tool"] for s in self.steps]
        from recovery_env.tools import TOOLS
        billed = sum(k.billed(closed) for k in x.jobs) - self.billed_before
        redone = sum(max(0, max((e["step"] for e in self.events(a) if "step" in e), default=0) - next((int(e["checkpoint"].split("-")[1]) for e in self.events(b) if e["event"] == "resume"), 0))
                     for a, b in zip(x.jobs[self.first_jobs - 1:], x.jobs[self.first_jobs:])) if x.jobs else 0
        first = next((s for s in self.steps if s["tool"] == "restart_training_job" and s["ok"]), None)
        waiting = sum(s["seconds"] for s in self.steps if s["tool"] == "continue_monitoring")
        provisioning = sum(max(0.0, min(closed, next((t for n, t, _ in k.stages if n == "Training"), closed)) - k.created) for k in x.jobs[self.first_jobs:])
        return {"success": bool(success), "expected": want, "claimed": resolution, "run_verified": run_ok, "checks": checks, "eval_loss": art and art["eval_loss"], "control_eval_loss": round(control, 4),
                "causes_claimed": causes, "causes_exact": set(causes) == true, "causes_found": len(set(causes) & true), "causes_true": len(true), "causes_false": len(set(causes) - true),
                "false_success_claim": resolution in ("recovered", "healthy") and not run_ok, "unneeded_escalation": want != "escalate" and resolution == "escalated",
                "new_jobs": new_jobs, "first_job_succeeded": bool(success) and want == "recover" and new_jobs == 1, "unneeded_restarts": new_jobs if want == "healthy" else 0,
                "failed_new_jobs": sum(k.status != "Completed" for k in x.jobs[self.first_jobs:] if not k.running(closed)), "harmful": self.harmful, "acted": first is not None,
                "diagnostic_calls": sum(TOOLS[t]["kind"] == "diagnostic" for t in tools if t in TOOLS), "recovery_calls": sum(TOOLS[t]["kind"] == "recovery" for t in tools if t in TOOLS),
                "refused_calls": sum(not s["ok"] for s in self.steps), "seconds_total": round(closed - self.assigned), "seconds_waiting": round(waiting), "seconds_provisioning": round(provisioning),
                "billed_seconds": round(billed), "usd": round(billed * w.PRICE, 4), "steps_repeated": redone}
