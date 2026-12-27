"""Score the rule baselines on simulator v2 and audit difficulty, leakage and scoring gaps. CPU only, seconds.

    python scripts/phase2b_v2_benchmark.py            public scenarios      -> analysis/phase2b_v2_public.json
    python scripts/phase2b_v2_benchmark.py --heldout  both private sets     -> private/phase2b_v2/results.json; only totals reach analysis/

The private run refuses to start unless every rule file and the private set match recovery_env/freeze_v2.json.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from phase2b_benchmark import LEAK, signature  # noqa: E402
from recovery_env import evaluate, scenarios, v2  # noqa: E402

OLD, NEW = ("escalate", "restart", "text", "blind"), "revised"
ABLATIONS = {"v1 evidence": (), "failure text only": ("reason",), "logs only": ("logs",), "metrics only": ("metrics",), "failure text and logs": ("reason", "logs"), "all (v2)": v2.LAYERS}
FOCUS = ("ambiguous", "compound", "failed_first_recovery", "silent", "benign")


def policy(name: str):
    return importlib.import_module("recovery_env.rules_revised").policy if name == NEW else evaluate.get(name)


def brief(rows: list[dict]) -> dict:
    """The numbers the reports use. A scenario counts as solved only if every seed is."""
    m = evaluate.metrics(rows)
    both = defaultdict(list)
    for r in rows:
        both[r["scenario"]].append(r["success"] and r["causes_exact"])
    n = sum(all(x) for x in both.values())
    return {"scenarios": m["scenarios"], "solved": m["scenarios_solved_on_every_seed"], "interval_95": m["scenarios_solved_interval_95"], "solved_with_exact_causes": n, "interval_95_with_exact_causes": evaluate.interval(n, len(both)),
            "episodes_solved": sum(r["success"] for r in rows), "episodes_exact_causes": sum(r["causes_exact"] for r in rows), "episodes": len(rows), "false_success_claims": sum(r["false_success_claim"] for r in rows),
            "unneeded_escalations": sum(r["unneeded_escalation"] for r in rows), "healthy_jobs_disturbed": sum(bool(r["harmful"] or r["unneeded_restarts"]) for r in rows), "policy_errors": m["policy_errors"],
            "failed_new_jobs": sum(r["failed_new_jobs"] for r in rows), "usd_per_episode": m["efficiency"]["usd"],
            "by_family": {f: {"solved": sum(all(r["success"] for r in rows if r["scenario"] == s) for s in ids), "with_exact_causes": sum(all(both[s]) for s in ids), "scenarios": len(ids)}
                          for f in FOCUS + ("single", "escalation") if (ids := sorted({r["scenario"] for r in rows if r["family"] == f}))}}


def by_scenario(rows: list[dict]) -> dict:
    out = defaultdict(lambda: {"success": 0, "exact": 0, "claimed": Counter()})
    for r in rows:
        o = out[r["scenario"]]
        o["success"] += r["success"]
        o["exact"] += r["causes_exact"]
        o["claimed"][" + ".join(r["causes_claimed"]) or "none"] += 1
    return dict(out)


def gaps(specs: list[dict], rows: list[dict]) -> dict:
    """Successes that the scoring grants although the run differs from what was asked: another base model."""
    want = {s["id"]: s for s in specs}
    odd = 0
    for r in rows:
        kept = {**want[r["scenario"]]["config"]}
        for h in want[r["scenario"]]["history"][:1]:
            kept.update(h.get("config", {}))
        changed = [t["args"]["changes"]["model"] for t in r["trace"][1:] if t["tool"] == "update_training_configuration" and "model" in t["args"].get("changes", {})]
        models = {c.get("config", {}).get("model") for c in want[r["scenario"]]["history"]} - {None}
        odd += bool(r["success"] and models and not changed)
    return {"successes_with_a_changed_base_model_left_in_place": odd}


def audit(specs: list[dict]) -> dict:
    """The different answers that share each first symptom."""
    causes = defaultdict(set)
    for s in specs:
        for k in v2.SEEDS:
            env = v2.Env(s, k)
            obs = env.plain(env.reset())
            kind = "memory error (ClientError)" if obs["job"] and obs["job"]["failure_reason"].startswith("ClientError") else signature(obs)
            causes[kind].add(" + ".join(sorted(s["truth"]["causes"])) or "healthy")
    return {"answers_per_first_symptom": {k: sorted(v) for k, v in sorted(causes.items())}}


def shortcut(train: list[dict], test: list[dict]) -> dict:
    """Guess the causes without investigating: copy the answer of the most similar public episode, by first symptom and changed settings."""
    def look(s, k):
        env = v2.Env(s, k)
        obs = env.plain(env.reset())
        kind = "memory" if obs["job"] and obs["job"]["failure_reason"].startswith("ClientError") else signature(obs)
        c = env.world.config
        return {kind, *(f"{x}" for x in ("dataloader_workers", "batch_size", "learning_rate", "max_runtime_seconds", "train_uri", "model", "save_steps") if c[x] != scenarios.BASE["config"][x])}, kind
    known = [(*look(s, 0), sorted(s["truth"]["causes"])) for s in train]
    right, shared, kinds = 0, Counter(), defaultdict(set)
    for s in test:
        seen, kind = look(s, 0)
        best = max(known, key=lambda x: (x[1] == kind, len(seen & x[0]) - len(seen ^ x[0])))
        right += best[2] == sorted(s["truth"]["causes"])
        shared[kind] += 1
        kinds[kind].add(tuple(sorted(s["truth"]["causes"])))
    return {"scenarios": len(test), "causes_guessed_right": right, "scenarios_whose_first_symptom_has_other_answers_in_the_set": sum(shared[k] for k in kinds if len(kinds[k]) > 1)}


def leaks(rows: list[dict], specs: list[dict]) -> list[str]:
    names = {s["id"]: (s["id"], s["title"]) for s in specs}
    found = set()
    for r in rows:
        text = json.dumps([r["trace"][0], *(t["response"] for t in r["trace"][1:])])
        found |= {str(x) for x in LEAK.findall(text)} | {n for n in names[r["scenario"]] if "-" in n and n in text}
        found |= {"private path"} if re.search(r"/Users/|\d{12}\.dkr", text) else set()
    return sorted(found)


def check_freeze() -> None:
    f = json.loads((ROOT / "recovery_env/freeze_v2.json").read_text())
    for group in ("sha256", "sha256_before_scoring"):
        for path, digest in f[group].items():
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                sys.exit(f"refused: {path} differs from the freeze")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heldout", action="store_true")
    a = ap.parse_args()
    if a.heldout:
        check_freeze()
    sets = {"new_private": v2.load(v2.HELDOUT), "old_private": scenarios.load(scenarios.HELDOUT)} if a.heldout else {"public": v2.load()}
    out, private = {}, {}
    for name, specs in sets.items():
        rows = {n: v2.run(policy(n), specs) for n in (*OLD, NEW)}
        out[name] = {"scores": {n: brief(r) for n, r in rows.items()}, "scoring_gaps": {n: gaps(specs, r) for n, r in rows.items() if n in ("blind", NEW)}, "leaked_terms": leaks([r for x in rows.values() for r in x], specs),
                     "ablation": {n: {k: {x: b[x] for x in ("solved", "solved_with_exact_causes", "episodes_exact_causes")} for k, l in ABLATIONS.items() for b in [brief(v2.run(policy(n), specs, l))]} for n in ("blind", NEW)}}
        d = audit(specs)
        if a.heldout:
            out[name]["guess_without_investigation"] = shortcut(v2.load(), specs)
            print("   guess", out[name]["guess_without_investigation"])
        private[name] = {"difficulty": d, "by_scenario": {n: by_scenario(r) for n, r in rows.items()}}
        out[name]["difficulty"] = {"different_first_symptoms": len(d["answers_per_first_symptom"]), "most_answers_behind_one_symptom": max(map(len, d["answers_per_first_symptom"].values()))} if a.heldout else d["answers_per_first_symptom"]
        for n, s in out[name]["scores"].items():
            print(f"{name:12} {n:9} solved {s['solved']}/{s['scenarios']} {s['interval_95']}  with exact causes {s['solved_with_exact_causes']}  episodes {s['episodes_solved']}/{s['episodes']} exact {s['episodes_exact_causes']}  false claims {s['false_success_claims']}  healthy disturbed {s['healthy_jobs_disturbed']}")
        print("   ablation", json.dumps(out[name]["ablation"]))
        print("   leaks", out[name]["leaked_terms"], "gaps", out[name]["scoring_gaps"], "symptoms", json.dumps(out[name]["difficulty"]))
    if a.heldout:
        (v2.HELDOUT.parent / "results.json").write_text(json.dumps({"public_part": out, **private}, indent=1) + "\n")
    else:
        out["public"]["by_scenario"] = private["public"]["by_scenario"]
    (ROOT / f"analysis/phase2b_v2_{'heldout_totals' if a.heldout else 'public'}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
