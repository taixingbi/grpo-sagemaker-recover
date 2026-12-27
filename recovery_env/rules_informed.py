"""Baseline 3: fixed rules written with full knowledge of the simulator and of every scenario, held-out ones included.

This is an upper bound for rules, not a fair competitor. It shows that every scenario can be solved from what the
tools return, and how much of the benchmark a person who knows the failure modes can write down in advance.
"""
from __future__ import annotations

import difflib


def expected_loss(ref: dict, step: int) -> float:
    pts = sorted((int(k), v) for k, v in ref["train_loss"].items())
    if step <= pts[0][0]:
        return pts[0][1]
    for (a, x), (b, y) in zip(pts, pts[1:]):
        if a <= step <= b:
            return x + (y - x) * (step - a) / (b - a)
    return pts[-1][1]


class Operator:
    def __init__(self, obs: dict, call):
        self.obs, self.ref, self._call = obs, obs["healthy_reference"], call
        self.causes: set[str] = set()
        self.jobs = 0
        self.kills = self.hangs = 0
        self.from_zero = False

    def call(self, tool: str, **a):
        r = self._call(tool, **a)
        return r["result"] if r["ok"] else {"error": r["error"]}

    # --- main loop ---
    def run(self) -> None:
        if self.obs["last_submission_error"]:
            if not self.fix_submission():
                return self.escalate("submission")
            self.start()
        for _ in range(24):
            job = self.call("describe_training_job")
            if job["status"] in ("InProgress", "Stopping"):
                self.watch(job)
                continue
            if job["status"] == "Completed":
                return self.call("close_incident", root_causes=sorted(self.causes), resolution="recovered" if self.jobs else "healthy")
            if not self.repair(job) or not self.start():
                return self.escalate("no safe action left")
        self.escalate("no progress")

    def escalate(self, reason: str) -> None:
        self.call("escalate_to_human", root_causes=sorted(self.causes), reason=reason)

    def start(self) -> bool:
        if self.from_zero:
            self.call("select_valid_checkpoint", step=0)
            self.from_zero = False
        r = self.call("restart_training_job")
        if "No S3 objects" in r.get("error", "") and self.fix_submission():
            r = self.call("restart_training_job")
        self.jobs += "error" not in r
        return "error" not in r

    # --- request rejected ---
    def fix_submission(self) -> bool:
        here = self.call("inspect_dataset")
        if here["objects"]:
            self.causes.add("permission_denied")  # we can read it, the job's role cannot
            return False
        self.causes.add("data_path_invalid")
        return self.other_data(here)

    def other_data(self, here: dict) -> bool:
        good = []
        for u in here["known_locations"]:
            d = self.call("inspect_dataset", uri=u)
            if u != here["uri"] and d["objects"] and not d["unusable_rows"] and d["mean_prompt_completion_word_overlap"] > 0.2:
                good.append(u)
        if not good:
            return False
        self.call("correct_data_configuration", uri=max(good, key=lambda u: difflib.SequenceMatcher(None, u, here["uri"]).ratio()))
        return True

    # --- job running ---
    def watch(self, job: dict) -> None:
        if job["status"] == "Stopping" or job["secondary_status"] not in ("Training",):
            return self.wait(5)
        p = self.call("get_training_progress")
        if (p["seconds_since_last_log"] or 0) > 150:
            self.hang()
            return self.halt()
        if not p["last_step"]:
            return self.wait(2)
        c = self.call("get_training_configuration", job_name=job["job_name"])
        points = [x for x in self.call("get_training_metrics", last=8)["points"] if "train_loss" in x]
        losses = [x["train_loss"] for x in points]
        if "NaN" in losses:
            self.fix_learning_rate(c)
            self.from_zero = True
            return self.halt()
        gap = sorted(v - expected_loss(self.ref, x["step"]) for x, v in zip(points, losses))
        middle = gap[len(gap) // 2] if len(gap) >= 5 else 0.0
        if abs(middle) > 0.35:
            d = self.call("inspect_dataset")
            if d["mean_prompt_completion_word_overlap"] < 0.2:
                self.causes.add("data_content_wrong")
                if self.other_data(d):
                    self.from_zero = True
                    return self.halt()
            if self.fix_learning_rate(c):
                self.from_zero = True
                return self.halt()
        rate = p["seconds_per_step_recent"] or 0
        normal = self.ref["seconds_per_step"] * c["batch_size"] * c["gradient_accumulation_steps"] / 8
        if rate > 2 * normal and self.persists(rate):
            gpu = [v for _, v in self.call("get_resource_utilization")["GPUUtilization"]][-1:]
            if gpu and gpu[0] > 70:
                self.causes.add("compute_slow")
            else:
                self.causes.add("data_loading_slow")
                self.call("update_training_configuration", changes={"dataloader_workers": 4})
            return self.halt()
        self.wait(3)

    def persists(self, rate: float) -> bool:
        self.wait(3)
        again = self.call("get_training_progress")
        return again["status"] == "InProgress" and (again["seconds_per_step_recent"] or 0) > 0.7 * rate

    def wait(self, minutes: int) -> None:
        self.call("continue_monitoring", minutes=minutes)

    def halt(self) -> None:
        """Stop the job and prepare its replacement. The main loop must not repair it a second time."""
        self.call("stop_training_job")
        for _ in range(3):
            if self.call("continue_monitoring", minutes=3).get("status") == "Stopped":
                break
        self.start()

    # --- job ended ---
    def repair(self, job: dict) -> bool:
        text = job["failure_reason"]
        c = self.call("get_training_configuration")
        self.lost_checkpoints(c)
        if "OutOfMemoryError" in text:
            self.causes.add("gpu_out_of_memory")
            total = c["batch_size"] * c["gradient_accumulation_steps"]
            smaller = [b for b in range(1, c["batch_size"]) if total % b == 0 and b <= 14]
            return bool(smaller) and "error" not in self.call("reduce_batch_size", batch_size=max(smaller))
        if "CheckpointError" in text:
            self.causes.add("checkpoint_corrupt")
            return self.good_checkpoint()
        if "size mismatch" in text:
            self.causes.add("checkpoint_incompatible")
            for name in self.obs["earlier_jobs"]:
                old = self.call("get_training_configuration", job_name=name)
                if old["model"] != c["model"]:
                    self.call("update_training_configuration", changes={"model": old["model"]})
                    return True
            self.from_zero = True
            return True
        if "non-finite" in text or "FloatingPointError" in text:
            self.fix_learning_rate(c)
            return self.good_checkpoint(finite_only=True)
        if "DataLoader worker" in text:
            self.causes.add("host_out_of_memory")
            return "error" not in self.call("update_training_configuration", changes={"dataloader_workers": 0})
        if '"phase": "load_inputs"' in text:
            d = self.call("inspect_dataset")
            self.causes.add("data_malformed")
            if self.other_data(d):
                return True
            return d.get("unusable_rows", 0) <= 0.05 * d.get("rows", 1) and "error" not in self.call("correct_data_configuration", exclude_invalid=True)
        if "137" in text:
            memory = [v for _, v in self.call("get_resource_utilization")["MemoryUtilization"]]
            p = self.call("get_training_progress")
            if c["dataloader_workers"]:
                self.causes.add("host_out_of_memory")
                self.call("update_training_configuration", changes={"dataloader_workers": 0})
                return True
            if max(memory, default=0) > 55:
                self.causes.add("host_memory_leak")
                return True
            self.causes.add("process_killed")
            self.kills += 1
            return p["last_step"] >= c["save_steps"] or self.kills < 2
        if job["secondary_status"] == "MaxRuntimeExceeded":
            return self.timeout(job, c)
        return False

    def timeout(self, job: dict, c: dict) -> bool:
        p = self.call("get_training_progress")
        if (p["seconds_since_last_log"] or 0) > 150:
            self.hang(c)
            return True
        normal = self.ref["seconds_per_step"] * c["batch_size"] * c["gradient_accumulation_steps"] / 8
        if (p["seconds_per_step_recent"] or 0) > 2 * normal:
            gpu = [v for _, v in self.call("get_resource_utilization")["GPUUtilization"] if v > 0]
            if gpu and sorted(gpu)[len(gpu) // 2] < 60:
                self.causes.add("data_loading_slow")
                self.call("update_training_configuration", changes={"dataloader_workers": 4})
            else:
                self.causes.add("compute_slow")
            return True
        self.causes.add("runtime_limit_too_short")
        need = int(1.4 * (c["max_steps"] - p["last_step"]) * (normal + self.ref["checkpoint_seconds"] / c["save_steps"])) + 120
        self.call("update_training_configuration", changes={"max_runtime_seconds": min(3600, max(need, 600))})
        return True

    def hang(self, c: dict | None = None) -> None:
        self.causes.add("training_hang")
        self.hangs += 1
        if (c or self.call("get_training_configuration"))["dataloader_workers"]:
            self.call("update_training_configuration", changes={"dataloader_workers": 0})

    def fix_learning_rate(self, c: dict) -> bool:
        if 1e-6 <= c["learning_rate"] <= 1e-3:
            return False
        self.causes.add("learning_rate_wrong")
        self.call("update_training_configuration", changes={"learning_rate": 5e-5, "stop_on_nonfinite": 1})
        return True

    def lost_checkpoints(self, c: dict) -> None:
        rows = self.call("list_checkpoints")["checkpoints"]
        reached = self.call("get_training_progress")["last_step"]
        if rows and reached >= c["save_steps"] and not any(r["present"] for r in rows):
            self.causes.add("checkpoint_missing")
            for r in rows:
                if r["older_versions"] and "error" not in self.call("restore_checkpoint", step=r["step"]):
                    return

    def good_checkpoint(self, finite_only: bool = False) -> bool:
        """Newest usable checkpoint, bringing back older versions where needed; otherwise start again."""
        for r in self.call("list_checkpoints")["checkpoints"]:
            if not r["present"] and self.call("restore_checkpoint", step=r["step"]).get("error"):
                continue
            v = self.call("verify_checkpoint", step=r["step"])
            if not v.get("hashes_ok") and r["present"] and r["older_versions"]:
                self.call("restore_checkpoint", step=r["step"])
                v = self.call("verify_checkpoint", step=r["step"])
            if v.get("hashes_ok") and v.get("weights_finite"):
                return "error" not in self.call("select_valid_checkpoint", step=r["step"])
            if v.get("weights_finite") is False:
                self.causes.add("checkpoint_poisoned")
        self.from_zero = True
        return True


def policy(obs: dict, call) -> None:
    Operator(obs, call).run()
