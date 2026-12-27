# Phase 2C: dataset and its audit

90 new scenarios: 28 public for development, 62 private for the test. All simulated.

| | Development (public) | Private |
|---|---|---|
| G1 messages | 4 | 10 |
| G2 new mechanisms | 7 | 14 |
| G3 incomplete observations | 5 | 9 |
| G4 conflicting signals | 5 | 9 |
| G5 several steps | 4 | 11 |
| G6 other environment | 3 | 9 |
| **Total** | **28** | **62** |
| Recover / healthy / escalate | 22 / 5 / 1 | 39 / 11 / 12 |
| Solved by their own solution, 3 seeds | 28 | 62 |

The private file stays outside this repository. Its SHA-256 was pushed before scoring, in `recovery_env/freeze_2c.json`. No earlier private set was reused.

## Independent mechanisms

The private set has **35 distinct fault mechanisms**, healthy cases excluded. The author first counted 37; the auditor corrected names.

- **21 occur in no public set.** 14 also occur in v1, v2 or the development set.
- With all missing permissions counted as one and all code defects as one, the total is 31.
- In G2, 14 mechanisms, 13 of them new to all public sets.
- Seeds are not counted as scenarios or mechanisms.

## Audit

A separate agent played every scenario before any method was scored. It saw no rules and no results. It changed 41 scenarios, 12 of them only in the mechanism name.

| Defect | Scenarios |
|---|---|
| False or duplicate mechanism names | 17 |
| Tool views that contradict each other | 12 |
| Other equally valid causes added | 8 |
| Contradicts real AWS or library behaviour | 4 |
| Fault condition too broad, so a valid repair failed | 3 |
| Second failure shown by an engine fault | 2 |
| Hidden scoring minimum, relaxed | 2 |
| Names that hinted at the answer | 2 |
| Evidence too thin | 1 |

A scenario can appear in more than one row. **Seven scenarios stay questionable** (G2 1, G3 1, G5 2, G6 3). They remain in the main result and are left out in a second one, as registered.

## Shortcuts that remain

| Policy without any diagnosis | Private scenarios solved |
|---|---|
| Restart up to three times | 9 of 62 |
| Wait | 11 of 62, all healthy ones |
| Hand over at once | 13 of 62 |

- A job that is still running at the start is healthy in 10 of 11 cases.
- A denied permission shown by `check_permissions` always means hand over (3 of 3).
- In 3 hand-over scenarios a policy may hand over before it has seen the deciding evidence. This is why exact causes are reported too.

## Limits

- **Same model family everywhere.** Scenarios, rules, audit and the tested agent are all by Claude models. No human reviewed the private set.
- 24 of the 62 private scenarios rest on assumed behaviour, by the author's own labels.
- **Hidden minimum length.** In two scenarios the sequence length must shrink, but not below a minimum that no tool shows. The effect is reported in [the agent results](phase2c_frontier_agent_results.md).
- The private set has now been used. **It is no longer a clean test for methods written after today.**

## Engine faults found by the audit, not corrected

The simulator was frozen, so these stay. The auditor worked around the first one in the affected scenarios.

1. Two failures within about 18 seconds can both appear in one job.
2. A rule that worsens the loss is applied again at each resume and removes some log lines.
3. GPU memory use is computed differently when another platform is given.
4. Smaller display errors: the upload stage listed twice, step 0 after a failed evaluation, a wrong traceback for a non-finite evaluation loss.
