"""Do the rules survive the same failure in other words? Public scenarios only, exploratory. Writes analysis/phase2b_v2_rewording.json."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from phase2b_v2_benchmark import policy  # noqa: E402
from recovery_env import evaluate, v2  # noqa: E402

VARIANTS = json.loads((ROOT / "configs/phase2b_v2_rewording.json").read_text())["variants"]


def reworder(v: dict):
    rules = [(re.compile(re.escape(a)), b.replace("\\", "\\\\")) for a, b in v.get("replace", [])] + [(re.compile(a), b) for a, b in v.get("replace_regex", [])]

    def change(o):
        if isinstance(o, str):
            for a, b in rules:
                o = a.sub(b, o)
            return o
        if isinstance(o, dict):
            return {k: change(x) for k, x in o.items()}
        return [change(x) for x in o] if isinstance(o, list) else o
    return change


def env(change):
    class Reworded(v2.Env):
        def reset(self):
            return change(super().reset())

        def step(self, name, args=None):
            return change(super().step(name, args))
    return Reworded


def main() -> None:
    specs, out = v2.load(), {}
    for name, v in VARIANTS.items():
        change, out[name] = reworder(v), {}
        touched = [s for s in specs if (e := v2.Env(s, 0)) and (lambda x: change(x) != x)([e.plain(e.reset()), e.world.job.reason if e.world.jobs else "", e.world.job.lines and [m for _, m in e.world.job.lines] if e.world.jobs else []])]
        for n in ("text", "blind", "revised"):
            row = {}
            for label, cls in (("original", v2.Env), ("reworded", env(change))):
                with patch.object(evaluate, "RecoveryEnv", cls):
                    rows = [evaluate.episode(policy(n), s, k) for s in touched for k in v2.SEEDS]
                row[label] = {"episodes": len(rows), "solved": sum(r["success"] for r in rows), "exact_causes": sum(r["causes_exact"] for r in rows),
                              "handed_over": sum(r["claimed"] == "escalated" for r in rows), "false_success_claims": sum(r["false_success_claim"] for r in rows)}
            out[name][n] = row
        print(f"{name:20} {len(touched)} scenarios  " + "  ".join(f"{n} solved {r['original']['solved']}->{r['reworded']['solved']} exact {r['original']['exact_causes']}->{r['reworded']['exact_causes']} of {r['original']['episodes']}" for n, r in out[name].items()))
    (ROOT / "analysis/phase2b_v2_rewording.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
