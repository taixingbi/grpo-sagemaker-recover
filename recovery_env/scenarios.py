"""Load scenarios. Files hold only what differs from the healthy project below."""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "recovery_env/scenarios_dev.json"                 # public, with its answers
HELDOUT = ROOT / "private/phase2b/scenarios_heldout.json"      # never committed
SEEDS = range(5)

BASE = {
    "config": {"model": "smollm2-135m", "train_uri": "data/v3/train", "max_runtime_seconds": 1800, "max_steps": 800, "batch_size": 8, "max_length": 512, "learning_rate": 5e-5,
               "warmup_steps": 10, "logging_steps": 10, "save_steps": 50, "save_total_limit": 2, "seed": 42, "precision": "fp16", "gradient_accumulation_steps": 1,
               "dataloader_workers": 0, "max_grad_norm": 1.0, "stop_on_nonfinite": 1},
    "datasets": {"data/v3/train": {"state": "ok"}}, "mechanisms": {}, "history": [{}],
}


def expand(s: dict) -> dict:
    out = copy.deepcopy(BASE) | {k: v for k, v in s.items() if k not in ("config", "datasets")}
    out["config"] = BASE["config"] | s.get("config", {})
    out["datasets"] = copy.deepcopy(s.get("datasets") or BASE["datasets"])
    return out


def load(path: Path = DEV) -> list[dict]:
    items = [expand(s) for s in json.loads(Path(path).read_text())["scenarios"]]
    if len({s["id"] for s in items}) != len(items):
        raise ValueError("duplicate scenario id")
    return items
