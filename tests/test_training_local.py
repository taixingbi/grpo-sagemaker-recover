"""Run the real training script on CPU with a tiny random model. Needs scripts/sm.py prepare (for the tokenizer)."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CHANNELS = ROOT / "datasets/raw/channels"
pytestmark = pytest.mark.skipif(not CHANNELS.is_dir(), reason="run: python scripts/sm.py prepare")

from training import checkpointing as ck  # noqa: E402

HP = {"max_steps": "6", "batch_size": "2", "max_length": "64", "logging_steps": "1", "save_steps": "2", "save_total_limit": "3", "warmup_steps": "1", "learning_rate": "1e-3"}


@pytest.fixture(scope="session")
def template(tmp_path_factory):
    """An /opt/ml tree with a 2-layer random model and the real tokenizer and data."""
    import torch
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    root = tmp_path_factory.mktemp("template")
    model = root / "input/data/model"
    tok = AutoTokenizer.from_pretrained(CHANNELS / "model")
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                 bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)).save_pretrained(model)
    tok.save_pretrained(model)
    shutil.copytree(CHANNELS / "train", root / "input/data/train")
    (root / "input/config").mkdir()
    return root


def start(template: Path, root: Path, **hp) -> subprocess.Popen:
    shutil.copytree(template, root, dirs_exist_ok=True)
    (root / "input/config/hyperparameters.json").write_text(json.dumps(HP | hp))
    env = os.environ | {"ML_ROOT": str(root), "HF_HUB_OFFLINE": "1", "HF_DATASETS_CACHE": str(root / "cache")}
    return subprocess.Popen([sys.executable, str(ROOT / "training/train.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def finish(p: subprocess.Popen) -> tuple[int, list[dict], str]:
    out, err = p.communicate(timeout=300)
    return p.returncode, [json.loads(x) for x in out.splitlines() if x.startswith('{"event"')], err


@pytest.fixture(scope="session")
def full_run(template, tmp_path_factory):
    root = tmp_path_factory.mktemp("full")
    code, events, err = finish(start(template, root))
    assert code == 0, err[-3000:]
    return root, events


def weights(root: Path):
    from safetensors.torch import load_file
    return load_file(root / "model/model.safetensors")


def losses(events):
    return {e["step"]: e["train_loss"] for e in events if "train_loss" in e}


def test_full_run_outputs(full_run):
    root, events = full_run
    assert [s for s, _ in ck.list_checkpoints(root / "checkpoints")] == [6, 4, 2]
    assert ck.verify(root / "model") == [] and all(ck.verify(p) == [] for _, p in ck.list_checkpoints(root / "checkpoints"))
    assert events[-1]["event"] == "completed" and not (root / "output/failure").exists()


def test_resume_skips_corrupt_checkpoint_and_matches_uninterrupted_run(template, full_run, tmp_path):
    import torch
    source, reference = full_run
    for step in (2, 4):
        shutil.copytree(source / f"checkpoints/checkpoint-{step}", tmp_path / f"checkpoints/checkpoint-{step}")
    with open(tmp_path / "checkpoints/checkpoint-4/optimizer.pt", "r+b") as h:
        h.seek(100)
        h.write(b"\x00\xff\x00\xff")
    code, events, err = finish(start(template, tmp_path))
    assert code == 0, err[-3000:]
    kinds = {e["event"]: e for e in events}
    assert kinds["checkpoint_rejected"]["checkpoint"] == "checkpoint-4" and kinds["resume"]["checkpoint"] == "checkpoint-2"
    assert losses(events) == {s: v for s, v in losses(reference).items() if s > 2}
    a, b = weights(source), weights(tmp_path)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_only_corrupt_checkpoints_is_an_explicit_failure(template, full_run, tmp_path):
    shutil.copytree(full_run[0] / "checkpoints/checkpoint-2", tmp_path / "checkpoints/checkpoint-2")
    (tmp_path / "checkpoints/checkpoint-2" / ck.MANIFEST).unlink()
    code, events, _ = finish(start(template, tmp_path))
    failure = json.loads((tmp_path / "output/failure").read_text())
    assert code == 1 and failure["error_type"] == "CheckpointError" and events[-1]["event"] == "failed"
    assert not (tmp_path / "model").exists()


def test_sigterm_saves_a_checkpoint_and_no_model(template, tmp_path):
    p = start(template, tmp_path, max_steps="100000", save_steps="100000")
    for line in p.stdout:
        if '"train_loss"' in line:
            break
    p.send_signal(signal.SIGTERM)
    code, events, err = finish(p)
    assert code == 143, err[-3000:]
    best, rejected = ck.latest_valid(tmp_path / "checkpoints")
    assert best and not rejected and events[-1]["event"] == "stopped_by_sigterm" and not (tmp_path / "model").exists()


# --- Phase 2B: the pilot's injection code, around the unchanged training script ---

def run_patched(template, root, patch, attempt=1, sizes=None, silence=None, **hp):
    sys.path.insert(0, str(ROOT))
    from injection import pilot2b
    shutil.copytree(template, root, dirs_exist_ok=True)
    (root / "input/config/hyperparameters.json").write_text(json.dumps(HP | hp))
    code = root / "code"
    code.mkdir()
    for n, body in pilot2b.code_files({"patch": patch}, attempt, sizes).items():
        if patch == "worker_memory" and n == "train.py":  # Linux starts workers by fork; also leave a trace that the patch ran
            body = body.replace(b"def step(n): pass", b"import multiprocessing as mp; mp.set_start_method('fork')\ndef step(n): pass")
            body = body.replace(b"def _fill(_): ", b"def _fill(_): (R / f'filled-{_}').touch(); ")
        (code / n).write_bytes(body)
    env = os.environ | {"ML_ROOT": str(root), "HF_HUB_OFFLINE": "1", "HF_DATASETS_CACHE": str(root / "cache")}
    p = subprocess.Popen([sys.executable, str(code / "launch.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    lines, last = [], [time.time()]

    def read():
        for x in p.stdout:
            lines.append(x)
            last[0] = time.time()
    threads = [threading.Thread(target=read), threading.Thread(target=lambda: errors.append(p.stderr.read()))]
    errors: list[str] = []
    [t.start() for t in threads]
    began = time.time()
    while p.poll() is None:
        time.sleep(0.2)
        stuck = silence and any('"train_loss"' in x for x in lines) and time.time() - last[0] > silence
        if stuck or time.time() - began > 120:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    [t.join() for t in threads]
    return p.returncode, [json.loads(x) for x in lines if x.startswith('{"event"')], "".join(errors)


def test_pilot_faults_take_effect_around_the_real_script(template, tmp_path):
    """All runs at once, because each is mostly start-up or waiting."""
    from concurrent.futures import ThreadPoolExecutor
    runs = {"leak": ("host_leak", {"sizes": {"gb": 0.01}}), "slow": ("slow_loading", {"sizes": {"seconds": 0.2}}), "workers": ("worker_memory", {"sizes": {"gb": 0.01}, "dataloader_workers": "2"}),
            "hang": ("hang_once", {"sizes": {"step": 4}, "silence": 6}), "hang_fixed": ("hang_once", {"sizes": {"step": 4}, "attempt": 2})}
    with ThreadPoolExecutor(5) as pool:
        got = {k: pool.submit(run_patched, template, tmp_path / k, patch, **kw) for k, (patch, kw) in runs.items()}
        got = {k: f.result() for k, f in got.items()}
    for k in ("leak", "slow", "workers", "hang_fixed"):
        code, events, err = got[k]
        assert code == 0 and events[-1]["event"] == "completed", (k, err[-2000:])
    times = [e["time"] for e in got["slow"][1] if "train_loss" in e]
    assert (times[-1] - times[0]) / (len(times) - 1) > 0.18
    code, events, _ = got["hang"]
    assert code != 0 and max(e["step"] for e in events if "train_loss" in e) == 3 and events[-1]["event"] != "completed"
    assert all((tmp_path / f"workers/filled-{i}").exists() for i in (0, 1))
