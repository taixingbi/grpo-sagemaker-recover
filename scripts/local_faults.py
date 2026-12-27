"""Break the real training script on CPU with a tiny model and record what it reports.

    python scripts/local_faults.py [case ...]     writes analysis/phase2b_local_faults.json (under a minute)
    python scripts/local_faults.py --curves       writes analysis/phase2b_local_curves.json (the real 135M model, slow)

The faults are applied by patching the process, not by editing training/train.py. No AWS, no GPU.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training import checkpointing as ck  # noqa: E402

CHANNELS = ROOT / "datasets/raw/channels"
OUT = ROOT / "analysis/phase2b_local_faults.json"
HP = {"max_steps": 12, "batch_size": 2, "max_length": 64, "logging_steps": 1, "save_steps": 4, "save_total_limit": 3, "warmup_steps": 1, "learning_rate": 1e-3}

# Code run before train.py. `step(n)` is called at the start of every training step.
PRELUDE = """
import runpy, sys, time, os
sys.path.insert(0, {training!r})
def step(n): pass
def load(): pass
{patch}
if __name__ == "__main__":
    import transformers, torch
    _t, _n = transformers.Trainer.training_step, [0]
    def _step(self, *a, **k):
        _n[0] += 1; step(_n[0]); return _t(self, *a, **k)
    transformers.Trainer.training_step = _step
    _c = transformers.Trainer.get_batch_samples
    def _batches(self, *a, **k):
        load(); return _c(self, *a, **k)
    transformers.Trainer.get_batch_samples = _batches
    sys.argv = [{train!r}]
    runpy.run_path({train!r}, run_name="__main__")
"""


def rewrite(root: Path, change) -> None:
    f = root / "input/data/train/train.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    f.write_text("".join(x if isinstance(x, str) else json.dumps(x) + "\n" for x in change(rows)))


def at(i: int, value):
    return lambda rows: rows[:i] + [value(rows[i]) if callable(value) else value] + rows[i + 1:]


def other_model(root: Path) -> None:
    make_model(root / "input/data/model", hidden=48)


def poison(root: Path) -> None:
    """A checkpoint saved after the weights became NaN: its hashes are correct."""
    import torch
    from safetensors.torch import load_file, save_file
    d = root / "checkpoints/checkpoint-8"
    w = load_file(d / "model.safetensors")
    save_file({k: torch.full_like(v, float("nan")) for k, v in w.items()}, d / "model.safetensors", metadata={"format": "pt"})
    ck.write_manifest(d, step=8)


def flip(root: Path) -> None:
    for s in (4, 8):
        with open(root / f"checkpoints/checkpoint-{s}/model.safetensors", "r+b") as h:
            h.seek(5000)
            h.write(b"\xff" * 64)


SLEEP = "def step(n):\n    time.sleep({})"
CASES: dict[str, dict] = {
    "control": {},
    "resume_control": {"resume": True},
    "sigkill": {"patch": "def step(n):\n    if n == 6: os.kill(os.getpid(), 9)"},
    "host_memory_growth": {"patch": "_x = []\ndef step(n):\n    _x.append(bytearray(os.urandom(1 << 20) * 150))", "kill_above_mb": 1500, "hp": {"max_steps": 40}},
    "loader_worker_killed": {"patch": "class _F: pass\n_seen = [0]\ndef load():\n    _seen[0] += 1\n    if _seen[0] == 4:\n        import multiprocessing as m\n        [os.kill(p.pid, 9) for p in m.active_children()]", "hp": {"dataloader_workers": 2}},
    "hang": {"patch": "def step(n):\n    while n == 6: time.sleep(1)", "term_after_silence": 12},
    "slow_loading": {"patch": "def load():\n    time.sleep(0.5)"},
    "slow_compute": {"patch": SLEEP.format(0.5)},
    "frequent_saves": {"hp": {"save_steps": 1}},
    "checkpoints_corrupt": {"resume": True, "setup": flip},
    "checkpoints_missing": {},
    "checkpoint_incompatible": {"resume": True, "setup": other_model},
    "checkpoint_nan_weights": {"resume": True, "setup": poison},
    "data_invalid_json": {"setup": lambda r: rewrite(r, at(900, '{"prompt": "Instruction: x", "completion": \n'))},
    "data_missing_field": {"setup": lambda r: rewrite(r, lambda rows: [{"completion": x["completion"]} for x in rows])},
    "data_null_prompt": {"setup": lambda r: rewrite(r, at(900, lambda x: {**x, "prompt": None}))},
    "data_wrong_type": {"setup": lambda r: rewrite(r, at(900, lambda x: {**x, "prompt": {"text": x["prompt"]}}))},
    "data_null_completion": {"setup": lambda r: rewrite(r, at(900, lambda x: {**x, "completion": None}))},
    "data_empty_completions": {"setup": lambda r: rewrite(r, lambda rows: [{**x, "completion": ""} for x in rows])},
    "data_empty_file": {"setup": lambda r: rewrite(r, lambda rows: [])},
    "data_file_missing": {"setup": lambda r: (r / "input/data/train/train.jsonl").unlink()},
    "learning_rate_huge": {"hp": {"learning_rate": 1e6, "max_steps": 40, "max_grad_norm": 0.0}},
    "learning_rate_huge_unguarded": {"hp": {"learning_rate": 1e6, "max_steps": 40, "max_grad_norm": 0.0, "stop_on_nonfinite": 0}},
    "learning_rate_tiny": {"hp": {"learning_rate": 1e-9}},
    "unknown_setting": {"hp": {"batchsize": 4}},
}


def shuffle_completions(root: Path) -> None:
    """Every answer belongs to another question."""
    rewrite(root, lambda rows: [{**x, "completion": rows[(i + 997) % len(rows)]["completion"]} for i, x in enumerate(rows)])


CURVE_HP = {"max_steps": 60, "batch_size": 4, "max_length": 128, "logging_steps": 5, "save_steps": 1000, "save_total_limit": 1, "warmup_steps": 5, "learning_rate": 5e-5}
CURVES: dict[str, dict] = {
    "healthy": {}, "healthy_seed_7": {"hp": {"seed": 7}},
    "learning_rate_5e-7": {"hp": {"learning_rate": 5e-7}},
    "learning_rate_5e-3": {"hp": {"learning_rate": 5e-3}},
    "learning_rate_1e-1": {"hp": {"learning_rate": 1e-1}},
    "learning_rate_10_no_clipping": {"hp": {"learning_rate": 10.0, "max_grad_norm": 0.0}},
    "completions_shuffled": {"setup": shuffle_completions},
    "completions_empty": {"setup": lambda r: rewrite(r, lambda rows: [{**x, "completion": ""} for x in rows])},
}


def make_model(path: Path, hidden: int = 32) -> None:
    import torch
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    tok = AutoTokenizer.from_pretrained(CHANNELS / "model")
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=hidden, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                 bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)).save_pretrained(path)
    tok.save_pretrained(path)


def rss_mb(pid: int) -> int:
    r = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(r or 0) // 1024


def execute(name: str, case: dict, template: Path, done: Path | None, work: Path, base: dict | None = None) -> dict:
    root = work / name
    shutil.copytree(template, root)
    if case.get("resume"):
        for s in (4, 8):
            shutil.copytree(done / f"checkpoints/checkpoint-{s}", root / f"checkpoints/checkpoint-{s}")
    if case.get("setup"):
        case["setup"](root)
    (root / "input/config/hyperparameters.json").write_text(json.dumps({k: str(v) for k, v in ((base or HP) | case.get("hp", {})).items()}))
    script = root / "run.py"
    script.write_text(PRELUDE.format(training=str(ROOT / "training"), train=str(ROOT / "training/train.py"), patch=case.get("patch", "")))
    env = os.environ | {"ML_ROOT": str(root), "HF_HUB_OFFLINE": "1", "HF_DATASETS_CACHE": str(root / "cache"), "OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}
    p = subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE, stderr=open(root / "stderr", "w"), text=True)
    lines, last, memory, stopped = [], [time.time()], [], None

    def read():
        for x in p.stdout:
            lines.append(x)
            last[0] = time.time()
    t = threading.Thread(target=read)
    t.start()
    while p.poll() is None:
        time.sleep(0.25)
        training = any('"train_loss"' in x for x in lines)
        memory.append(rss_mb(p.pid))
        if case.get("kill_above_mb") and memory[-1] > case["kill_above_mb"]:
            p.kill()  # stands in for the kernel's out-of-memory killer
            stopped = "killed by the harness above the memory limit"
            break
        if training and case.get("term_after_silence") and time.time() - last[0] > case["term_after_silence"]:
            p.send_signal(signal.SIGTERM)
            time.sleep(5)
            stopped = "SIGTERM ignored, then SIGKILL" if p.poll() is None else "ended after SIGTERM"
            p.kill()
            break
    p.wait()
    t.join()
    events = [json.loads(x) for x in lines if x.startswith('{"event"')]
    m = [e for e in events if "train_loss" in e]
    failure = root / "output/failure"
    libs = r"/[^\s\"']*/(?=site-packages/|lib/python3)"
    hide = lambda s: re.sub(libs, "", re.sub(r"\(pid\(s\) [\d, ]+\)|pid \d+", "pid N", s.replace(str(root), "/opt/ml").replace(str(ROOT / "training"), "/opt/ml/input/data/code")))  # noqa: E731
    return {"exit_code": 128 - p.returncode if p.returncode < 0 else p.returncode, "failure": json.loads(hide(failure.read_text())) if failure.exists() else None,
            "events": [e["event"] for e in events if e["event"] != "metric"], "last_step": max((e["step"] for e in m), default=0),
            "losses": [round(e["train_loss"], 3) if e["train_loss"] == e["train_loss"] else "NaN" for e in m],
            "seconds_per_step": round((m[-1]["time"] - m[0]["time"]) / (len(m) - 1), 3) if len(m) > 1 else None,
            "eval_loss": next((e["eval_loss"] for e in events if e["event"] == "completed"), None),
            "peak_rss_mb": max(memory, default=0), "harness": stopped,
            "stderr_tail": [hide(x) for x in (root / "stderr").read_text().strip().splitlines() if "resource_tracker" not in x][-2:] if p.returncode else []}


def curves() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        template = work / "template"
        shutil.copytree(CHANNELS / "model", template / "input/data/model")
        shutil.copytree(CHANNELS / "train", template / "input/data/train")
        (template / "input/config").mkdir(parents=True)
        with ThreadPoolExecutor(3) as pool:
            jobs = {n: pool.submit(execute, n, c, template, None, work, CURVE_HP) for n, c in CURVES.items()}
            keep = ("exit_code", "failure", "last_step", "losses", "eval_loss", "seconds_per_step")
            results = {"settings": CURVE_HP, "runs": {n: {k: j.result()[k] for k in keep} for n, j in jobs.items()}}
    (ROOT / "analysis/phase2b_local_curves.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
    for n, r in results["runs"].items():
        print(n, r["exit_code"], r["losses"], r["eval_loss"], r["seconds_per_step"], r["failure"])
    return 0


def main() -> int:
    if sys.argv[1:] == ["--curves"]:
        return curves()
    chosen = sys.argv[1:] or list(CASES)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        template = work / "template"
        make_model(template / "input/data/model")
        shutil.copytree(CHANNELS / "train", template / "input/data/train")
        (template / "input/config").mkdir()
        results = {"control": execute("control", {}, template, None, work)}
        with ThreadPoolExecutor(4) as pool:
            jobs = {n: pool.submit(execute, n, CASES[n], template, work / "control", work) for n in chosen if n != "control"}
            results |= {n: j.result() for n, j in jobs.items()}
    if not sys.argv[1:]:
        OUT.write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
    for n, r in results.items():
        print(f"{n:30} exit {r['exit_code']:3} steps {r['last_step']:3} s/step {r['seconds_per_step']} rss {r['peak_rss_mb']} loss {r['losses'][:2]}..{r['losses'][-2:]} eval {r['eval_loss']} {r['harness'] or ''}"
              f"\n    {r['events']}\n    {json.dumps(r['failure'])[:420]}\n    {str(r['stderr_tail'])[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
