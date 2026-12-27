"""Run the real training script on CPU with four of the new faults and compare its failure record with the simulator's.

    python scripts/phase2c_local_runs.py       writes analysis/phase2c_local_runs.json (under a minute)

It checks the error type, the phase and where in the log the failure appears. It says nothing about SageMaker or a GPU.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import local_faults as lf  # noqa: E402
from phase2c_local_errors import small_disk  # noqa: E402
from recovery_env import v3  # noqa: E402

OPTION = "import trl\n_C = trl.SFTConfig\ntrl.SFTConfig = lambda **k: _C(**(k | {!r}))"


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        template = work / "template"
        lf.make_model(template / "input/data/model")
        shutil.copytree(lf.CHANNELS / "train", template / "input/data/train")
        (template / "input/config").mkdir()
        small, mounted = small_disk(work)

        def on_small_disk(root: Path) -> None:
            (root / "checkpoints").symlink_to(small, target_is_directory=True)

        def small_vocabulary(root: Path) -> None:
            from transformers import LlamaConfig, LlamaForCausalLM
            LlamaForCausalLM(LlamaConfig(vocab_size=2000, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2)).save_pretrained(root / "input/data/model")
        cases = {"d-scheduler-name": {"patch": OPTION.format({"lr_scheduler_type": "cosine_decay"})}, "d-package-missing": {"patch": OPTION.format({"optim": "adamw_bnb_8bit"})},
                 "d-token-ids": {"setup": small_vocabulary}}
        if mounted:
            cases["d-disk-full"] = {"setup": on_small_disk, "hp": {"save_steps": 2, "save_total_limit": 9}}
        try:
            with ThreadPoolExecutor(4) as pool:
                real = {k: j.result() for k, j in {k: pool.submit(lf.execute, k, c, template, None, work) for k, c in cases.items()}.items()}
        finally:
            if mounted:
                import subprocess
                subprocess.run(["hdiutil", "detach", "-quiet", "-force", mounted], check=False)
    specs, rows = {s["id"]: s for s in v3.load()}, {}
    for k, r in real.items():
        env = v3.Env(specs[k])
        env.reset()
        job = env.world.job
        sim = json.loads(next(x for _, x in job.lines if x.startswith('{"event": "failed"')))
        events = [json.loads(x)["event"] for _, x in sorted(job.lines, key=lambda x: x[0]) if x.startswith('{"event"')]
        f = r["failure"] or {}
        rows[k] = {"real": {"error_type": f.get("error_type"), "phase": f.get("phase"), "message": (f.get("message") or "")[:160], "events": r["events"], "exit_code": r["exit_code"]},
                   "simulated": {"error_type": sim["error_type"], "phase": sim["phase"], "message": sim["message"][:160], "events": [e for e in events if e != "metric"]}}
        same = {x: rows[k]["real"][x] == rows[k]["simulated"][x] for x in ("error_type", "phase")} | {"text": rows[k]["real"]["message"][:60] == rows[k]["simulated"]["message"][:60], "data_line_before_failure": ("data" in r["events"]) == ("data" in events)}
        rows[k]["same"] = same
        print(k, same, "\n   real", rows[k]["real"], "\n   sim ", rows[k]["simulated"])
    (ROOT / "analysis/phase2c_local_runs.json").write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
