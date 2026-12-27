"""Phase 2B cloud pilot: one real SageMaker run per unverified mechanism, plus its fix. Nothing runs without an approved budget."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

from injection.budget import Ledger
from monitoring.aws import AwsCallError
from training import job

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/phase2b_pilot.json"
ENTRYPOINT = ["python3", "/opt/ml/input/data/code/launch.py"]

# Patches run inside the training process before train.py. They cause the real effect; none prints a message.
PATCHES = {
    # Each worker really allocates and touches the memory.
    "worker_memory": """
import torch.utils.data as D
_init = D.DataLoader.__init__
def _fill(_): globals().setdefault("_held", []).append(bytearray(b"x") * int({gb} * (1 << 30)))
def _patched(self, *a, **k):
    if k.get("num_workers"): k["worker_init_fn"] = _fill
    _init(self, *a, **k)
D.DataLoader.__init__ = _patched
""",
    "host_leak": "_held = []\ndef step(n): _held.append(bytearray(b'x') * int({gb} * (1 << 30)))",
    "hang_once": "def step(n):\n    while FIRST and n == {step}: time.sleep(1)",
    "slow_loading": """
import torch.utils.data as D
_get = D._utils.fetch._MapDatasetFetcher.fetch
def _slow(self, index): time.sleep({seconds}); return _get(self, index)
D._utils.fetch._MapDatasetFetcher.fetch = _slow
""",
}
SIZES = {"worker_memory": {"gb": 2.9}, "host_leak": {"gb": 0.045}, "hang_once": {"step": 60}, "slow_loading": {"seconds": 1.8}}

WRAPPER = """import os, runpy, sys, time
from pathlib import Path
HERE, R, FIRST = Path(__file__).resolve().parent, Path(os.environ.get("ML_ROOT", "/opt/ml")), {first}
sys.path.insert(0, str(HERE))
def step(n): pass
{patch}
import transformers
_t, _n = transformers.Trainer.training_step, [0]
def _step(self, *a, **k):
    _n[0] += 1; step(_n[0]); return _t(self, *a, **k)
transformers.Trainer.training_step = _step
sys.argv = [str(HERE / "train_main.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def load() -> dict:
    return json.loads(CONFIG.read_text())


def run_id(case: dict) -> str:
    """Opaque, so the job name says nothing about the fault."""
    return hashlib.sha256(f"phase2b:{case['id']}".encode()).hexdigest()[:10]


def code_files(case: dict, attempt: int, sizes: dict | None = None) -> dict[str, bytes]:
    """launch.py starts train.py. With a patch, train.py is a wrapper around the unchanged script."""
    src = {n: (ROOT / "training" / n).read_bytes() for n in ("launch.py", "train.py", "checkpointing.py")}
    if case["patch"]:
        patch = PATCHES[case["patch"]].format(**(sizes or SIZES[case["patch"]]))
        src["train_main.py"] = src["train.py"]
        src["train.py"] = WRAPPER.format(first=attempt == 1, patch=patch).encode()
    return src


def settings(base: dict, case: dict, attempt: int) -> dict:
    cfg = copy.deepcopy(base)
    cfg["hyperparameters"] |= case["hp"]
    if attempt == 1 and "limit" in case:
        cfg["max_runtime_seconds"] = case["limit"]
    if attempt == 2:
        cfg["hyperparameters"] |= case["fix"]
    job.validate(cfg)
    return cfg


def request(cfg: dict, case: dict, attempt: int, *, bucket: str, role_arn: str, inputs_prefix: str) -> dict:
    r = job.build_request(cfg, run_id=run_id(case), attempt=attempt, bucket=bucket, role_arn=role_arn, inputs_prefix=inputs_prefix)
    r["AlgorithmSpecification"]["ContainerEntrypoint"] = ENTRYPOINT
    ch = {c["ChannelName"]: c["DataSource"]["S3DataSource"] for c in r["InputDataConfig"]}
    ch["code"]["S3Uri"] = f"s3://{bucket}/inputs/{run_id(case)}-{attempt}/code/"
    if case.get("data"):
        ch["train"]["S3Uri"] = f"s3://{bucket}/inputs/{run_id(case)}-1/train/"
    return r


def data_files(case: dict, train: Path) -> dict[str, bytes]:
    rows = [json.loads(x) for x in (train / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    if case["data"] == "null_prompt":
        rows[900]["prompt"] = None
    elif case["data"] == "shuffled":
        answers = [r["completion"] for r in rows]
        rows = [r | {"completion": answers[(i + 997) % len(rows)]} for i, r in enumerate(rows)]
    else:
        raise ValueError(case["data"])
    return {"train.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode(), "eval.jsonl": (train / "eval.jsonl").read_bytes()}


def plan(base: dict, p: dict) -> dict:
    jobs = [(c["id"], a, job.max_compute_cost(settings(base, c, a))) for c in p["cases"] for a in ((1, 2) if c["fix"] is not None else (1,))]
    return {"cases": len(p["cases"]), "jobs": len(jobs), "worst_case_compute_usd": round(sum(x[2] for x in jobs), 2), "compute_limit_usd": p["budget_usd"] - p["non_compute_allowance_usd"]}


class Pilot:
    """Runs cases one job at a time. State is on disk, so an interrupted controller continues without a second submission."""

    def __init__(self, platform, base: dict, p: dict, root: Path, ledger: Ledger, inputs_prefix: str, train: Path):
        self.aws, self.base, self.p, self.root, self.ledger, self.inputs, self.train = platform, base, p, Path(root), ledger, inputs_prefix, train

    def attempt(self, case: dict, n: int) -> dict:
        f = self.root / "runs" / f"{case['id']}-{n}.json"
        if f.exists():
            return json.loads(f.read_text())
        cfg = settings(self.base, case, n)
        r = request(cfg, case, n, bucket=self.aws.bucket, role_arn=self.aws.role_arn, inputs_prefix=self.inputs)
        name = r["TrainingJobName"]
        if not (name in self.ledger.jobs and self.aws.exists(name)):
            if busy := self.aws.running():
                raise RuntimeError(f"another job is running: {busy}")
            self.aws.put_code(f"inputs/{run_id(case)}-{n}/code", code_files(case, n))
            if case.get("data") and n == 1:
                self.aws.put_code(f"inputs/{run_id(case)}-1/train", data_files(case, self.train))
            self.ledger.reserve(name, job.max_compute_cost(cfg))
            try:
                self.aws.submit(cfg, r)
            except AwsCallError as e:
                if not e.transient:  # rejected: no job, no cost
                    self.ledger.settle(name, 0.0, 0)
                raise
        d = self.aws.wait(name, timeout=cfg["max_runtime_seconds"] + 5400)
        billed = d.get("BillableTimeInSeconds")
        self.ledger.settle(name, (billed or 0) * cfg["price_usd_per_hour"] / 3600, billed)
        out = {"case": case["id"], "attempt": n, "job": name, "status": d["TrainingJobStatus"], "evidence": self.aws.evidence(d)}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(out, default=str))
        return out

    def run(self, only: str | None = None) -> None:
        for case in self.p["cases"]:
            if only and case["id"] != only:
                continue
            first = self.attempt(case, 1)
            states = [first["status"]]
            if case["fix"] is not None and first["status"] != "Completed":
                states.append(self.attempt(case, 2)["status"])
            print(f"{time.strftime('%T')} case {case['id']} {states} settled=${self.ledger.settled:.3f}", flush=True)
            done = self.root / "runs" / f"{case['id']}-cleaned"
            if not done.exists():
                for prefix in (f"runs/{run_id(case)}", f"inputs/{run_id(case)}-1", f"inputs/{run_id(case)}-2"):
                    self.aws.cleanup(prefix)
                done.touch()
