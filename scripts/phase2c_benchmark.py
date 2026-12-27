"""Score every method on the same Phase 2C scenarios and seeds, by track, with paired tests.

    python scripts/phase2c_benchmark.py --dev        -> analysis/phase2c_dev.json
    python scripts/phase2c_benchmark.py --heldout    -> private/phase2c/results.json (by scenario), analysis/phase2c_heldout_totals.json (totals only)

The rules run here (seconds). Agent runs are read from the file that scripts/phase2c_agent.py wrote. Decision criteria: configs/phase2c_criteria.json.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery_env import v3  # noqa: E402
from recovery_env.evaluate import interval  # noqa: E402

# "Blind" policies need no diagnosis. They show what a score is worth; they are not rule baselines.
BLIND = {"blind restart": "restart_only", "blind wait": "wait_only", "blind hand-over": "hand_over"}
RULES = {"B0": "rules_text", "B1": "rules_blind", "B2": "rules_revised", "B3": "rules_generic"}


def rule_episode(job):
    name, spec, seed = job
    policy = getattr(importlib.import_module("scripts.phase2c_validate"), BLIND[name]) if name in BLIND else importlib.import_module(f"recovery_env.{RULES[name]}").policy
    r = v3.episode(policy, spec, seed)
    return name, {k: v for k, v in r.items() if k != "trace"}


def share(rows, key):
    return round(sum(bool(key(r)) for r in rows) / len(rows), 3) if rows else None


def solved(rows) -> dict[str, bool]:
    by = defaultdict(list)
    for r in rows:
        by[r["scenario"]].append(r["success"])
    return {k: all(v) for k, v in by.items()}


def summary(rows: list[dict]) -> dict:
    s = solved(rows)
    fix, well, hand = ([r for r in rows if r["expected"] == k] for k in ("recover", "healthy", "escalate"))
    mean = lambda k: round(statistics.mean(r[k] for r in rows), 3)  # noqa: E731
    out = {"runs": len(rows), "scenarios": len(s), "solved": sum(s.values()), "solved_interval_95": interval(sum(s.values()), len(s)), "success": share(rows, lambda r: r["success"]),
           "root_causes_exact": share(rows, lambda r: r["causes_exact"]), "joint": share(rows, lambda r: r["success"] and r["causes_exact"]), "verified_recovery": share(fix, lambda r: r["success"] and r["autonomous"]),
           "recovery_and_exact_cause": share(fix, lambda r: r["success"] and r["autonomous"] and r["causes_exact"]), "healthy_left_alone": share(well, lambda r: r["success"]), "healthy_disturbed": share(well, lambda r: r["unneeded_restarts"] or r["harmful"]),
           "correct_escalation": share(hand, lambda r: r["escalated_correctly"]), "unneeded_escalation": share(fix + well, lambda r: r["unneeded_escalation"]), "false_success": share(rows, lambda r: r["false_success_claim"]),
           "runs_with_refused_call": share(rows, lambda r: r["refused_calls"]), "refused_calls": mean("refused_calls"), "failed_new_jobs": mean("failed_new_jobs"), "diagnostic_calls": mean("diagnostic_calls"), "recovery_calls": mean("recovery_calls"),
           "new_jobs": mean("new_jobs"), "simulated_minutes": round(mean("seconds_total") / 60, 1), "estimated_job_usd": mean("usd"), "policy_errors": sum(r["policy_error"] is not None for r in rows)}
    if "agent" in rows[0]:
        a = [r["agent"] for r in rows]
        t = [sum(m["outputTokens"] or 0 for m in x["models"].values()) for x in a]
        i = [sum((m["inputTokens"] or 0) + (m["cacheReadInputTokens"] or 0) + (m["cacheCreationInputTokens"] or 0) for m in x["models"].values()) for x in a]
        out["agent"] = {"decision_seconds_median": statistics.median(x["seconds"] for x in a), "decision_seconds_max": max(x["seconds"] for x in a), "turns_mean": round(statistics.mean(x["turns"] for x in a), 1), "output_tokens_mean": round(statistics.mean(t)),
                        "input_tokens_mean": round(statistics.mean(i)), "list_price_usd_mean": round(statistics.mean(x["list_price_usd"] for x in a), 3), "list_price_usd_total": round(sum(x["list_price_usd"] for x in a), 2),
                        "model": sorted({x["model"] for x in a}), "effort": sorted({x["effort"] for x in a}), "program": sorted({x["program"] for x in a}), "prompt_sha256": sorted({x["prompt_sha256"] for x in a}), "tools_sha256": sorted({x["tools_sha256"] for x in a})}
    return out


def compare(a: list[dict], b: list[dict], mechanism: dict[str, str], draws: int = 10000) -> dict:
    """a minus b on scenarios solved."""
    x, y = solved(a), solved(b)
    assert set(x) == set(y)
    only_a, only_b = sum(x[k] and not y[k] for k in x), sum(y[k] and not x[k] for k in x)
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    groups = defaultdict(list)
    for k in x:
        groups[mechanism[k]].append(x[k] - y[k])
    g, rng = list(groups.values()), random.Random(0)
    means = sorted(sum(map(sum, s)) / sum(map(len, s)) for s in (rng.choices(g, k=len(g)) for _ in range(draws)))
    return {"scenarios": len(x), "difference": round((only_a - only_b) / len(x), 3), "interval_95": [round(means[int(q * draws)], 3) for q in (0.025, 0.975)], "only_first": only_a, "only_second": only_b, "mcnemar_p": round(p, 5), "mechanisms": len(g)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--dev", action="store_true")
    which.add_argument("--heldout", action="store_true")
    ap.add_argument("--without", type=Path, help="JSON list of scenario ids to leave out")
    a = ap.parse_args()
    specs = v3.load(v3.DEV if a.dev else v3.HELDOUT)
    if a.without:
        specs = [s for s in specs if s["id"] not in json.loads(a.without.read_text())]
    ids, mechanism = {s["id"] for s in specs}, {s["id"]: s["mechanism"] for s in specs}
    seeds = [0] if a.dev else [0, 1]
    with ProcessPoolExecutor(8) as pool:
        done = list(pool.map(rule_episode, [(n, s, k) for n in [*RULES, *BLIND] for s in specs for k in seeds], chunksize=8))
    methods = defaultdict(list)
    for name, r in done:
        methods[name].append(r)
    f = ROOT / ("analysis/phase2c_agent_dev.json" if a.dev else "private/phase2c/agent.json")
    if f.exists():
        for r in json.loads(f.read_text())["runs"]:
            if r["scenario"] in ids and r["seed"] in seeds:
                methods[r["agent"]["model"] + ("" if r["agent"]["effort"] == "medium" else " " + r["agent"]["effort"])].append({k: v for k, v in r.items() if k != "trace"})
    complete = {n: r for n, r in methods.items() if len(r) == len(ids) * len(seeds)}
    result = {"seeds": seeds, "incomplete": {n: len(r) for n, r in methods.items() if n not in complete}, "all": {n: summary(r) for n, r in complete.items()},
              "by_track": {t: {n: summary([x for x in r if x["track"] == t]) for n, r in complete.items()} for t in v3.TRACKS}, "paired": {}}
    best = max((n for n in complete if n in RULES), key=lambda n: sum(solved(complete[n]).values()))
    for n in complete:
        if n != best:
            result["paired"][f"{n} minus {best}"] = compare(complete[n], complete[best], mechanism)
            pick = lambda r: [x for x in r if x["track"] in ("G2", "G5")]  # noqa: E731
            result["paired"][f"{n} minus {best}, G2 and G5"] = compare(pick(complete[n]), pick(complete[best]), mechanism)
    result["added_after_scoring"] = {}
    for n in complete:                           # not registered: shown for context, not used for the decision
        if n not in RULES and n not in BLIND:
            result["added_after_scoring"][f"{n} minus B2"] = compare(complete[n], complete["B2"], mechanism)
            floor = {s["id"] for s in specs if isinstance(s["truth"].get("must_keep", {}).get("max_length"), dict)}
            lenient = {m: [r | {"success": r["success"] or (r["scenario"] in floor and r["claimed"] == "recovered" and all(v for k, v in r["checks"].items() if k != "settings_kept"))} for r in complete[m]] for m in (n, best)}
            result["added_after_scoring"][f"{n} minus {best}, any shorter length accepted where the length must shrink"] = compare(lenient[n], lenient[best], mechanism) | {"solved": {m: sum(solved(r).values()) for m, r in lenient.items()}}
    for n, v in result["all"].items():
        print(f"{n:20} solved {v['solved']}/{v['scenarios']} {v['solved_interval_95']} causes {v['root_causes_exact']} joint {v['joint']} recovery {v['verified_recovery']} healthy {v['healthy_left_alone']} escalation {v['correct_escalation']} false {v['false_success']} | "
              + " ".join(f"{t} {result['by_track'][t][n]['solved']}/{result['by_track'][t][n]['scenarios']}" for t in v3.TRACKS))
    print(json.dumps({"best_rules": best, "incomplete": result["incomplete"], "paired": {k: v for k, v in result["paired"].items() if "blind" not in k and k[:2] not in RULES}, "added_after_scoring": result["added_after_scoring"]}, indent=1))
    if a.without:
        return 0
    if a.dev:
        (ROOT / "analysis/phase2c_dev.json").write_text(json.dumps(result, indent=1) + "\n")
    else:
        rows = {n: [{k: r[k] for k in ("scenario", "seed", "success", "claimed", "expected", "causes_claimed", "causes_exact", "false_success_claim", "new_jobs", "policy_error", "track", "mechanism")} for r in v] for n, v in complete.items()}
        (ROOT / "private/phase2c/results.json").write_text(json.dumps(result | {"rows": rows}, indent=1) + "\n")
        (ROOT / "analysis/phase2c_heldout_totals.json").write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
