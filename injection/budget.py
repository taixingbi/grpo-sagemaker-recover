"""Cumulative spending control. The worst case of every job is reserved before launch."""
from __future__ import annotations

import json
import time
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    """Append-only JSON lines: one "reserve" per job, then one "settle" with the billed seconds."""

    def __init__(self, path: Path, compute_limit: float):
        self.path, self.limit = Path(path), compute_limit
        self.jobs: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                if r["kind"] == "reserve":  # a second reservation follows a rejected request
                    self.jobs.pop(r["job"], None)
                self.jobs.setdefault(r["job"], {}).update({r["kind"]: r["usd"]})

    def _write(self, kind: str, job: str, usd: float, **extra) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as h:
            h.write(json.dumps({"time": time.time(), "kind": kind, "job": job, "usd": round(usd, 6), **extra}) + "\n")
        self.jobs.setdefault(job, {})[kind] = usd

    @property
    def committed(self) -> float:
        """Settled cost of finished jobs plus the worst case of unfinished ones."""
        return sum(j.get("settle", j.get("reserve", 0.0)) for j in self.jobs.values())

    @property
    def settled(self) -> float:
        return sum(j.get("settle", 0.0) for j in self.jobs.values())

    def reserve(self, job: str, usd: float) -> None:
        if job in self.jobs and self.jobs[job].get("settle") != 0:  # restart of the runner
            return
        if self.committed + usd > self.limit + 1e-9:
            raise BudgetExceeded(f"{job} could cost ${usd:.3f}; committed ${self.committed:.3f} of ${self.limit:.2f}")
        self.jobs.pop(job, None)  # settled at zero: the request was rejected, so a retry needs a new reservation
        self._write("reserve", job, usd)

    def settle(self, job: str, usd: float, billed_seconds: int | None) -> None:
        """Record the final cost. Without a billed time the cost is unknown, so the full reservation stays."""
        if "settle" in self.jobs.get(job, {}):
            return
        if billed_seconds is None:
            self._write("settle", job, self.jobs[job]["reserve"], billed_seconds=None, estimated=True)
        else:
            self._write("settle", job, usd, billed_seconds=billed_seconds)
