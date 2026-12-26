"""Download the pinned model and dataset, verify them, and build the job's input channels."""
from __future__ import annotations

import json
import random
import shutil
import urllib.request
from pathlib import Path

from training.checkpointing import sha256

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw" / "inputs"
CODE_FILES = ("train.py", "checkpointing.py")


def fetch(base: str, files: dict[str, str], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name, digest in files.items():
        path = dest / name
        if not (path.exists() and sha256(path) == digest):
            with urllib.request.urlopen(base + name, timeout=300) as r, open(path, "wb") as h:
                shutil.copyfileobj(r, h)
        if sha256(path) != digest:
            raise RuntimeError(f"checksum mismatch: {name}")


def to_example(row: dict) -> dict:
    context = f"\n\nContext:\n{row['context'].strip()}" if row["context"].strip() else ""
    return {"prompt": f"Instruction:\n{row['instruction'].strip()}{context}\n\nResponse:\n", "completion": row["response"].strip()}


def split(rows: list[dict], n_train: int, n_eval: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Deterministic, disjoint train and eval subsets; exact duplicate examples are dropped first."""
    unique = list({json.dumps(e, sort_keys=True): e for e in map(to_example, rows) if e["completion"]}.values())
    if len(unique) < n_train + n_eval:
        raise ValueError(f"need {n_train + n_eval} examples, have {len(unique)}")
    random.Random(seed).shuffle(unique)
    return unique[:n_train], unique[n_train:n_train + n_eval]


def prepare(cfg: dict, out: Path) -> Path:
    """Create out/{code,model,train}, ready to upload as SageMaker channels."""
    m, d = cfg["model"], cfg["dataset"]
    fetch(f"https://huggingface.co/{m['id']}/resolve/{m['revision']}/", m["files"], RAW / "model")
    fetch(f"https://huggingface.co/datasets/{d['id']}/resolve/{d['revision']}/", d["files"], RAW / "dolly")
    for sub in ("code", "model", "train"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for name in CODE_FILES:
        shutil.copyfile(ROOT / "training" / name, out / "code" / name)
    for name in m["files"]:
        shutil.copyfile(RAW / "model" / name, out / "model" / name)
    with open(RAW / "dolly" / next(iter(d["files"])), encoding="utf-8") as h:
        rows = [json.loads(line) for line in h]
    for name, part in zip(("train", "eval"), split(rows, d["train_examples"], d["eval_examples"], d["seed"])):
        with open(out / "train" / f"{name}.jsonl", "w", encoding="utf-8") as h:
            h.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in part)
    return out
