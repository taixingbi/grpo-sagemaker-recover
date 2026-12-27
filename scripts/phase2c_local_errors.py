"""Provoke the errors used by the public Phase 2C scenarios on CPU, with the installed libraries, and record their exact texts.

    python scripts/phase2c_local_errors.py        writes recovery_env/v3_messages.json (under a minute)

Each case is a few lines run in its own process. Texts that need a GPU, a driver or AWS cannot be produced here; they are listed in
DOCUMENTED with their source and are marked so in the output. No AWS, no GPU, no download.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "recovery_env/v3_messages.json"
TINY = """
import torch, os
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments, AutoTokenizer
torch.manual_seed(0)
def model(vocab=64, **k):
    return LlamaForCausalLM(LlamaConfig(vocab_size=vocab, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, **k))
def rows(n=16, vocab=64, length=8):
    return [{"input_ids": torch.randint(0, vocab, (length,)), "labels": torch.randint(0, vocab, (length,))} for _ in range(n)]
def trainer(m=None, data=None, **k):
    a = dict(output_dir="out", max_steps=4, per_device_train_batch_size=2, report_to="none", use_cpu=True, disable_tqdm=True, save_strategy="no", logging_steps=1) | k
    return Trainer(model=m or model(), args=TrainingArguments(**a), train_dataset=data or rows())
"""
CASES = {
    "optimizer_package": "trainer(optim='adamw_bnb_8bit').train()",
    "attention_package": "model(attn_implementation='flash_attention_2')",
    "scheduler_name": "trainer(lr_scheduler_type='cosine_decay')",
    "optimizer_name": "trainer(optim='adamw8bit')",
    "token_out_of_range": "trainer(data=rows(vocab=90)).train()",
    "disk_full": "from safetensors.torch import save_file\nsave_file({'w': torch.zeros(8_000_000)}, os.environ['SMALL_DISK'] + '/model.safetensors')",
    "disk_full_torch": "torch.save({'w': torch.zeros(8_000_000)}, os.environ['SMALL_DISK'] + '/optimizer.pt')",
    "precision_unsupported": "trainer(bf16=True, fp16=True)",
}
DOCUMENTED = {
    "device_assert": {"error": "RuntimeError: CUDA error: device-side assert triggered\nCUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.\nFor debugging consider passing CUDA_LAUNCH_BLOCKING=1\nCompile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.\n",
                      "where": "PyTorch, c10/cuda (CUDAException.cpp and get_cuda_check_suffix)"},
    "driver_too_old": {"error": "RuntimeError: The NVIDIA driver on your system is too old (found version 12040). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx Alternatively, go to: https://pytorch.org to install a PyTorch version that has been compiled with your version of the CUDA driver.",
                       "where": "PyTorch, torch/csrc/cuda/Module.cpp and c10/cuda/CUDAFunctions.cpp"},
    "capacity": {"error": "CapacityError: Unable to provision requested ML compute capacity.", "where": "AWS re:Post, AWS Batch user guide (prefix CapacityError)"},
    "internal": {"error": "InternalServerError: We encountered an internal error. Please try again.", "where": "SageMaker user reports"},
    "script_error": {"error": "AlgorithmError: ExecuteUserScriptError:\nExitCode 1\nErrorMessage \"\"", "where": "sagemaker-training toolkit, errors.py"},
}


def small_disk(tmp: Path) -> tuple[str, str | None]:
    """A volume of 12 MB (macOS); elsewhere /dev/full has no equivalent for new files, so the cases are skipped."""
    if sys.platform != "darwin":
        return "", None
    image, mount = tmp / "small.dmg", tmp / "small"
    mount.mkdir()
    subprocess.run(["hdiutil", "create", "-quiet", "-size", "12m", "-fs", "HFS+", "-volname", "small", str(image)], check=True)
    subprocess.run(["hdiutil", "attach", "-quiet", "-nobrowse", "-mountpoint", str(mount), str(image)], check=True)
    return str(mount), str(mount)


def execute(code: str, tmp: Path, small: str) -> dict:
    with tempfile.TemporaryDirectory(dir=tmp) as cwd:
        script = Path(cwd) / "train.py"
        script.write_text(TINY + code + "\n")
        p = subprocess.run([sys.executable, str(script)], cwd=cwd, capture_output=True, text=True, timeout=120,
                           env={"PATH": "/usr/bin:/bin", "HOME": cwd, "SMALL_DISK": small, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1"})
        err = p.stderr[p.stderr.rfind("Traceback (most recent call last):"):] if "Traceback" in p.stderr else p.stderr[-1500:]
        err = err.replace(str(Path(cwd).resolve()), "/opt/ml/input/data/code").replace(cwd, "/opt/ml/input/data/code").replace(small or "\0", "/opt/ml/checkpoints")
        err = re.sub(r"/[^\s\"']*/lib/python3\.\d+/", "/usr/local/lib/python3.12/", err)
        m = re.search(r"^([A-Za-z_][\w.]*(?:Error|Exception|Interrupt)\b.*)", err, re.M | re.S)
        return {"exit_code": p.returncode, "error": m[1].strip() if m else None, "trace": err[: m.start()].strip() if m else err.strip()[-800:], "source": "local"}


def main(cases=None, out: Path = OUT, documented=None) -> int:
    cases, documented = cases or CASES, DOCUMENTED if documented is None else documented
    with tempfile.TemporaryDirectory() as tmp:
        small, mounted = small_disk(Path(tmp))
        try:
            with ThreadPoolExecutor(6) as pool:
                jobs = {k: pool.submit(execute, v, Path(tmp), small) for k, v in cases.items() if small or "SMALL_DISK" not in v}
                found = {k: j.result() for k, j in jobs.items()}
        finally:
            if mounted:
                subprocess.run(["hdiutil", "detach", "-quiet", "-force", mounted], check=False)
    found |= {k: {**v, "source": "documented"} for k, v in documented.items()}
    out.write_text(json.dumps(found, indent=1) + "\n")
    for k, v in found.items():
        print(f"{k:24} {v['source']:10} exit {v.get('exit_code')}  {(v['error'] or v.get('trace', ''))[:230]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
