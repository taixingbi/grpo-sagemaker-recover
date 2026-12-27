"""Simulator v2: the frozen v1 world with the evidence that real jobs were seen to give.

v1 decides what happens. v2 changes what the caller sees of it, in three layers that can be switched off for comparison:
  reason   the failure text SageMaker gives when host memory runs out          [M] pilot P1, P2 (2 of 2 jobs)
  logs     tracebacks, progress bars and the trainer's own lines               [M] three tracebacks, progress bars; [L] five tracebacks
  metrics  GPU use often reads near zero in healthy minutes; no points before training starts   [M] 27 full minutes of 56 jobs
Two mechanisms for harmless oddities are new: `memory_plateau` and `log_noise`                  [A] not observed as such
[M] measured on SageMaker, [L] same script on CPU, [A] assumption.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from unittest.mock import patch

from recovery_env import evaluate, scenarios, world as w
from recovery_env.env import RecoveryEnv
from recovery_env.scenarios import SEEDS

ROOT = Path(__file__).resolve().parents[1]
MESSAGES = json.loads((ROOT / "recovery_env/v2_messages.json").read_text())
PUBLIC = ROOT / "recovery_env/scenarios_v2.json"        # new public scenarios; the 18 of v1 are used as well
HELDOUT = ROOT / "private/phase2b_v2/scenarios_heldout.json"
LAYERS = ("reason", "logs", "metrics")
# Readings of GPUUtilization in 27 full minutes of normal training: 9 were 0, 4 were 3 to 11, 14 were 93 to 100. [M]
GPU_ZERO, GPU_LOW = 9 / 27, 4 / 27
TRACES = {"OutOfMemoryError": "gpu_memory", "CheckpointError": "checkpoint", "FloatingPointError": "nonfinite", "DatasetGenerationError": "invalid_json", "ValueError": "null_prompt",
          "AttributeError": "null_completion", "RuntimeError": "size_mismatch"}


class World(w.World):
    layers = LAYERS

    def simulate(self, j: w.Job) -> None:
        super().simulate(j)
        m = {k: w.active(self.mech.get(k), j.n) for k in ("memory_plateau", "log_noise", "worker_memory", "host_leak")}
        if m["memory_plateau"]:
            self.plateau(j, m["memory_plateau"])
        # In v1 only a death by host memory adds this last load entry. A kill from outside does not.
        starved = j.reason.endswith("exit code: 137") and j.load[-1][1:] == (0.0, 3.0, 0.6)
        if starved:
            by_worker = j.config["dataloader_workers"] > 0 and (m["worker_memory"] or (m["host_leak"] or {}).get("only_with_workers"))
            self.starve(j, j.load[-1][0], bool(by_worker))
        if "logs" in self.layers:
            self.dress(j)
        for x in (m["log_noise"] or {}).get("lines", []):
            at = self.moment(j, x.get("step", 0))
            if at is not None:
                j.lines.append((at, x["text"]))
        j.lines.sort(key=lambda x: x[0])

    def moment(self, j: w.Job, step: int) -> float | None:
        if not step:
            return j.lines[0][0] + 0.5
        return next((t + 0.01 for t, meta in j.trace if meta["step"] == step), None)

    @staticmethod
    def plateau(j: w.Job, rule: dict) -> None:
        """Host memory rises, then stays level: file cache or a buffer that fills once. The job is not affected."""
        first = j.trace[0][1]["step"] if j.trace else 0
        points = [(t, rule["gb"] * min(1.0, (meta["step"] - first) / rule["ramp_steps"])) for t, meta in j.trace]
        load, i, extra, base = [], 0, 0.0, (0.0, 3.0, 0.6)
        for t, gpu, cpu, host in sorted(j.load + [(t, None, None, None) for t, _ in points[::5]], key=lambda x: x[0]):
            while i < len(points) and points[i][0] <= t:
                extra, i = points[i][1], i + 1
            if gpu is None:
                gpu, cpu, host = base
            base = (gpu, cpu, host)
            load.append((t, gpu, cpu, min(host + extra, 0.95 * w.HOST_GB)))
        j.load = load

    def starve(self, j: w.Job, t: float, by_worker: bool) -> None:
        """Host memory ran out. SageMaker names it in its own words and gives no exit code. [M]"""
        if by_worker and "logs" in self.layers:  # the main process notices the dead worker [M]
            pid = 60 + random.Random(j.name).randrange(60)
            j.log(t, "failed", error_type="RuntimeError", phase="train", step=max((s["step"] for x, s in j.trace if x <= t), default=0), message=f"DataLoader worker (pid {pid}) is killed by signal: Killed. ")
        if "reason" in self.layers:
            j.reason = MESSAGES["memory_reason"]["text"]

    @staticmethod
    def dress(j: w.Job) -> None:
        """Add the lines that surround the script's own events in a real log stream."""
        out = []
        for t, text in j.lines:
            e = json.loads(text)
            out.append((t, text))
            if e["event"] == "data":
                n = len(MESSAGES["progress"]["lines"])
                out += [(t - 0.6 + 0.12 * i if i < 4 else t + 0.1 * i, x) for i, x in enumerate(MESSAGES["progress"]["lines"][:n])]
            elif e["event"] == "metric" and "train_loss" in e:
                out.append((t + 0.001, str({"loss": e["train_loss"], "grad_norm": e["grad_norm"], "learning_rate": e["learning_rate"], "epoch": round(e["step"] * j.config["batch_size"] / 1936, 4)})))
            elif e["event"] == "failed":
                key = "worker_killed" if "DataLoader worker" in e["message"] else TRACES.get(e["error_type"])
                if key:
                    kind = MESSAGES[key]["error"].split(":")[0]
                    out += [(t + 0.002, MESSAGES[key]["trace"]), (t + 0.003, f"{kind}: {e['message']}")]
        j.lines = out


class Env(RecoveryEnv):
    """The same episode, tools and scoring as v1."""

    def __init__(self, spec: dict, seed: int = 0, layers=LAYERS):
        super().__init__(spec, seed)
        self.layers = tuple(layers)

    def reset(self) -> dict:
        with patch.object(w, "World", type("World", (World,), {"layers": self.layers})):
            return super().reset()

    def events(self, j) -> list[dict]:
        return [json.loads(m) for _, m in self.visible(j) if m.startswith('{"event"')]

    def get_resource_utilization(self, job_name):
        j = self.find(job_name)
        series = super().get_resource_utilization(job_name)
        if "metrics" not in self.layers:
            return series
        begin = next((t for s, t, _ in j.stages if s == "Training"), float("inf")) - 10
        rng, gpu = random.Random(f"{j.name}:gpu"), []
        for t, v in series["GPUUtilization"]:
            u, low = rng.random(), rng.uniform(3, 11)  # drawn for every point, so a later look repeats the earlier values
            gpu.append([t, v if v <= 5 or u > GPU_ZERO + GPU_LOW else 0.0 if u < GPU_ZERO else round(min(v, low), 1)])
        return {k: [p for p in (gpu if k == "GPUUtilization" else s) if p[0] >= begin] for k, s in series.items()}

    def verify(self, causes: list, resolution: str) -> dict:
        """Where the evidence cannot separate two causes, the scenario lists each accepted answer."""
        r = super().verify(causes, resolution)
        others = [set(x) for x in self.spec["truth"].get("also_accepted", [])]
        if set(causes) in others:
            r |= {"causes_exact": True, "causes_false": 0, "causes_found": r["causes_true"]}
        return r


def load(path: Path | None = None) -> list[dict]:
    """The public set by default: 18 scenarios of v1 and the new ones."""
    return scenarios.load(path) if path else scenarios.load() + scenarios.load(PUBLIC)


def episode(policy, spec: dict, seed: int, layers=LAYERS) -> dict:
    with patch.object(evaluate, "RecoveryEnv", lambda s, k: Env(s, k, layers)):
        return evaluate.episode(policy, spec, seed)


def run(policy, specs: list[dict], layers=LAYERS, seeds=SEEDS) -> list[dict]:
    return [episode(policy, s, k, layers) for s in specs for k in seeds]


def solve(spec: dict, seed: int) -> dict:
    """Play the scenario's own solution, a list of [tool, arguments]. ["wait"] waits until the job has ended."""
    env = Env(spec, seed)
    env.reset()
    for tool, *args in spec["solution"]:
        if env.done:
            break
        if tool == "wait":
            while not env.done and env.step("continue_monitoring", {"minutes": 60})["result"].get("status") in ("InProgress", "Stopping"):
                pass
        elif not (r := env.step(tool, *args))["ok"]:
            raise AssertionError(f"{spec['id']} seed {seed}: {tool} refused: {r['error']}")
    return env.result
