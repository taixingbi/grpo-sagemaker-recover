"""Which repaired nodes fail again within 7 days? StepFun trace, simple rules only.

This is the only recovery-related question that the public traces can answer: return a repaired
node to service, or keep it out. The rules were listed before the first run; all are reported.
CPU only. Output: analysis/phase3/repeat_faults.csv.
"""
from __future__ import annotations

import pandas as pd

from common import ANALYSIS, load_stepfun, pair_faults

WINDOW = 7.0  # days


def table() -> pd.DataFrame:
    f = pair_faults(load_stepfun()).sort_values(["node_id", "start_day", "end_day"])
    g = f.groupby("node_id")
    f["next_gap"] = g.start_day.shift(-1) - f.end_day
    f["earlier"] = g.cumcount()
    f["since_last"] = f.start_day - g.end_day.shift(1)
    f["repeat"] = f.next_gap.lt(WINDOW)
    # A repair in the last 7 days of the trace has no full window to observe.
    return f[f.end_day <= load_stepfun().event_time.max() - WINDOW]


def rules(f: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "always expect a repeat": pd.Series(True, f.index),
        "any earlier fault": f.earlier > 0,
        "two or more earlier faults": f.earlier > 1,
        "earlier fault ended less than 7 days before": f.since_last < 7,
        "earlier fault ended less than 30 days before": f.since_last < 30,
        "repair took under 24 hours": f.duration_h < 24,
        "cause recorded as unknown": f.Desc.str.contains("unknown", case=False),
    }


def main() -> None:
    f = table()
    rows = [{"rule": name, "faults": len(f), "repeats": int(f.repeat.sum()), "flagged": int(m.sum()),
             "flagged_and_repeated": int((m & f.repeat).sum()), "precision": (m & f.repeat).sum() / m.sum(),
             "recall": (m & f.repeat).sum() / f.repeat.sum()} for name, m in rules(f).items()]
    t = pd.DataFrame(rows).round(3)
    (ANALYSIS / "phase3").mkdir(exist_ok=True)
    t.to_csv(ANALYSIS / "phase3" / "repeat_faults.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
