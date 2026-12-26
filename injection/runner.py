"""Run episodes: inject, observe, recover, verify. Restartable; never replaces a failed episode."""
from __future__ import annotations

import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from injection import scenarios as sc
from injection.budget import Ledger
from monitoring.aws import AwsCallError
from monitoring.jobs import TERMINAL
from training import job


class Runner:
    def __init__(self, platform, cfg: dict, p: dict, root: Path, ledger: Ledger, inputs_prefix: str):
        self.aws, self.cfg, self.p, self.root, self.ledger, self.inputs = platform, cfg, p, Path(root), ledger, inputs_prefix

    # --- state on disk ---
    def path(self, ep: dict) -> Path:
        return self.root / "episodes" / f"{ep['id']}.json"

    def load(self, ep: dict) -> dict:
        f = self.path(ep)
        return json.loads(f.read_text()) if f.exists() else {"episode": ep, "attempts": {}, "steps": {}, "notes": [], "done": False}

    def save(self, st: dict) -> None:
        f = self.path(st["episode"])
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, default=str))
        tmp.replace(f)

    def once(self, st: dict, name: str, action) -> None:
        """Run a side effect at most once per episode, recording its result and time."""
        if name not in st["steps"]:
            result = action()
            st["steps"][name] = {"time": time.time(), "result": result}
            self.save(st)

    # --- one job ---
    def attempt(self, st: dict, n: int) -> dict:
        key = str(n)
        if key in st["attempts"]:
            return st["attempts"][key]
        ep = st["episode"]
        cfg, req = sc.request(self.cfg, self.p, ep, n, bucket=self.aws.bucket, role_arn=self.aws.role_arn, inputs_prefix=self.inputs)
        name, limit = req["TrainingJobName"], job.max_compute_cost(cfg)
        known = name in self.ledger.jobs and self.aws.exists(name)
        if not known:
            if busy := self.aws.running():
                raise RuntimeError(f"another job is running: {busy}")
            self.once(st, f"code-{n}", lambda: self.aws.put_code(f"inputs/{ep['id']}-{n}/code", sc.code_files(self.p, ep, n)))
            self.ledger.reserve(name, limit)
            submitted = time.time()
            try:
                self.aws.submit(cfg, req)
            except AwsCallError as e:
                if e.transient:
                    raise  # outcome unknown: keep the reservation and let a restart look again
                self.ledger.settle(name, 0.0, 0)
                a = {"job": name, "submitted": submitted, "rejected": e.to_dict(), "request": self.visible_request(req)}
                st["attempts"][key] = a
                self.save(st)
                return a
        d = self.aws.wait(name, timeout=cfg["max_runtime_seconds"] + 5400)
        if d["TrainingJobStatus"] not in TERMINAL:
            raise RuntimeError(f"{name} did not end")
        billed = d.get("BillableTimeInSeconds")
        self.ledger.settle(name, (billed or 0) * cfg["price_usd_per_hour"] / 3600, billed)
        a = {"job": name, "request": self.visible_request(req), "evidence": self.aws.evidence(d)}
        if d["TrainingJobStatus"] == "Completed":
            a["to_verify"] = {"ModelArtifacts": d["ModelArtifacts"]}  # checked in the background; see verify_pending
        st["attempts"][key] = a
        self.save(st)
        return a

    @staticmethod
    def visible_request(req: dict) -> dict:
        return {"hyperparameters": req["HyperParameters"], "max_runtime_seconds": req["StoppingCondition"]["MaxRuntimeInSeconds"],
                "resources": req["ResourceConfig"], "input_uris": {c["ChannelName"]: c["DataSource"]["S3DataSource"]["S3Uri"] for c in req["InputDataConfig"]}}

    # --- one episode ---
    def run(self, ep: dict, controls: dict[int, str]) -> dict:
        st = self.load(ep)
        if st["done"]:
            return st
        s, step = ep["scenario"], self.p["seed_checkpoint_step"]
        if s == "F03":
            self.once(st, "seed", lambda: self.aws.copy_checkpoint(controls[ep["repetition"]], ep["id"], step))
            self.once(st, "damage", lambda: self.aws.damage_checkpoint(ep["id"], step, ep["offset"]))
        first = self.attempt(st, 1)
        if s != "C00":
            if status(first) == "Completed":
                st["notes"].append("the fault did not stop the job; no recovery was attempted")
            else:
                if s == "F03":
                    self.once(st, "restore", lambda: self.aws.restore_checkpoint(ep["id"], step))
                self.attempt(st, 2)
        st["done"] = True
        self.save(st)
        return st

    # --- model checks: about 500 MB each, so they run beside the next job. Only this thread writes state. ---
    def verify_pending(self, pool: ThreadPoolExecutor, checks: dict[tuple, Future], schedule: list[dict], final: bool = False) -> None:
        """Start checks for completed jobs and record finished ones. With `final`, wait for all and raise on failure."""
        for ep in schedule:
            st = self.load(ep)
            for n, a in st["attempts"].items():
                if not st["done"] or "to_verify" not in a:
                    continue
                f = checks.get((ep["id"], n)) or checks.setdefault((ep["id"], n), pool.submit(self.aws.verify_model, a["to_verify"]))
                if not final and not f.done():
                    continue
                if error := f.exception():
                    if final:
                        raise error
                    print(f"model check of {a['job']} will be retried: {type(error).__name__}", flush=True)
                    del checks[(ep["id"], n)]
                    continue
                a["model"] = f.result()
                del a["to_verify"]
                self.save(st)

    def run_all(self, episodes: list[dict], schedule: list[dict]) -> None:
        controls = {e["repetition"]: e["id"] for e in schedule if e["scenario"] == "C00"}
        checks: dict[tuple, Future] = {}
        with ThreadPoolExecutor(1) as pool:
            try:
                for i, ep in enumerate(episodes, 1):
                    st = self.run(ep, controls)
                    print(f"{time.strftime('%T')} episode {i}/{len(episodes)} {ep['id']} attempts={[status(a) for a in st['attempts'].values()]} "
                          f"settled=${self.ledger.settled:.3f}", flush=True)
                    self.verify_pending(pool, checks, schedule)
                    self.sweep(schedule)
            finally:  # also after a budget stop: finished jobs still get their check
                self.verify_pending(pool, checks, schedule, final=True)
                self.sweep(schedule)

    def sweep(self, schedule: list[dict]) -> None:
        """Delete S3 objects of finished episodes. A control is kept until its dependent episode is finished."""
        states = {e["id"]: self.load(e) for e in schedule}
        for e in schedule:
            st = states[e["id"]]
            needed = e["scenario"] == "C00" and any(
                x["scenario"] == "F03" and x["repetition"] == e["repetition"] and not states[x["id"]]["done"] for x in schedule)
            unchecked = any("to_verify" in a for a in st["attempts"].values())
            if st["done"] and not unchecked and not needed and "cleanup" not in st["steps"]:
                prefixes = [f"runs/{e['id']}"] + [f"inputs/{e['id']}-{n}" for n in st["attempts"]]
                self.once(st, "cleanup", lambda: [self.aws.cleanup(x) for x in prefixes])


def status(attempt: dict) -> str:
    return "Rejected" if "rejected" in attempt else attempt["evidence"]["metadata"]["status"]
