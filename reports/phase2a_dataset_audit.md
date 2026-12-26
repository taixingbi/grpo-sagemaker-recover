# Phase 2A dataset audit

[datasets/phase2a](../datasets/phase2a) holds 30 episodes in three files, joined by an opaque episode ID.

| File | Contents | Show to an agent? |
|---|---|---|
| `observations.jsonl` | The first attempt: request, status, failure reason, logs, metrics, checkpoints | Yes |
| `labels/labels.jsonl` | True cause, injection, recovery action, whether the injection worked | **No** |
| `outcomes/outcomes.jsonl` | Results, timing and cost of both attempts | **No** |

## Checks

| Check | Result |
|---|---|
| Episodes | 30: 5 of each scenario, no duplicates, none replaced |
| Valid labels | 28 of 30. The two failed F05 injections are marked `injection_valid: false` |
| Injection terms in observations | None found by a pattern search of every record |
| AWS account ID, bucket name, request IDs | Not present; replaced or removed |
| Rows | Sorted by random ID, not by run order |

**Use only rows with `injection_valid.ok` as examples of a fault.** The two failed F05 rows are completed jobs with a short limit.

## Missing data

Missing values are left empty, not filled in.

- **F04** has no job, so no status, logs, metrics or exit code.
- **F02** has no error message, because the process was killed.
- **F05** has no failure reason or exit code from SageMaker.
- **Instance metrics are sparse:** about one point per minute, so each job has only one to six. They cannot show a trend.

## Limits on use

1. **The faults are too easy to tell apart.** Five text checks on the first attempt (API error, `OutOfMemoryError`, `CheckpointError`, `MaxRuntimeExceeded`, exit code 137) identify all 28 valid episodes. This dataset can test a pipeline, but it cannot show that an agent diagnoses better than simple rules.
2. **Some settings give the label away.** Batch size 32 appears only in F01, the path ending in `training/` only in F04, and a short limit or 800 steps only in F05. In F01, F04 and F05 the setting is itself the fault, but `max_steps: 800` is only a side effect. Remove it before any diagnosis test.
3. **The labels are public,** in this repository. Do not use this set as a blind test.
4. **It is small and narrow:** one model, one instance type, one Region, one day, and one cause per symptom.
5. **The logs come from our own training script,** which reports errors in a tidy form. Real jobs are messier.
6. **The control group is clean.** It has no harmless warnings that an agent might mistake for a fault.
