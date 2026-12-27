# Phase 2C: results of the rule baselines

**The strongest rules, B3, solve 59 of 62 private scenarios.** The older rules solve 25 to 38. All simulated, two seeds each.

| Method | Solved | 95% interval | Success with exact causes | Verified recovery | Healthy left alone | Correct hand-over | False success claims |
|---|---|---|---|---|---|---|---|
| B0 text | 25 | 29 to 53% | 23% | 8% | 100% | 83% | 8.1% |
| B1 original | 37 | 47 to 71% | 47% | 39% | 82% | 100% | 0% |
| B2 revised | 38 | 49 to 72% | 50% | 41% | 82% | 100% | 0% |
| **B3 generic** | **59** | **87 to 98%** | **91%** | **90%** | **100%** | **100%** | **1.6%** |

"Solved" means success on both seeds. The other shares are over runs.

| Track | B0 | B1 | B2 | B3 | Scenarios |
|---|---|---|---|---|---|
| G1 messages | 3 | 7 | 7 | 9 | 10 |
| G2 new mechanisms | 4 | 6 | 5 | 13 | 14 |
| G3 incomplete observations | 5 | 6 | 6 | 9 | 9 |
| G4 conflicting signals | 7 | 8 | 8 | 8 | 9 |
| G5 several steps | 2 | 6 | 7 | 11 | 11 |
| G6 other environment | 4 | 4 | 5 | 9 | 9 |

## What B0 to B2 show

They generalize poorly outside the faults they were written for. On G2 they mostly hand over, which is safe. **Part of the gap is not about reasoning**: they do not know the new settings, tools and cause names, so many repairs are out of their reach.

## What B3 does differently

B3 (`recovery_env/rules_generic.py`, 1,089 lines) has procedures instead of one rule per fault:

- It reads packages, allowed values, versions and limits out of any error text and maps them to settings.
- It checks disk, memory, driver, tokenizer, positions and permissions without needing a text.
- It compares the failed settings with an earlier job that got further, or with the usual ones.
- It waits for late logs, repeats refused calls and withdraws a cause if the same failure returns.

## How far to trust it

- **B3 has an advantage that real rules would not have.** Its author read the simulator, so its memory, speed and disk estimates follow the simulator's own constants.
- On scenarios by its own author, first runs scored 80 to 97%. On the private set it scored 95%.
- B3 was written by an LLM agent in about 16 minutes. We did not test how long a person would need, or how B3 ages when software changes.
- It takes about 3 milliseconds of computing per incident and costs nothing to run.
