# Phase 2B cloud pilot: interim results

**Status: incomplete.** 4 of 9 cases are done. Since 2026-12-26 21:58, AWS has refused new jobs with `ResourceLimitExceeded`; the cause is unknown ([investigation](aws_job_rejections_2026-12-26.md)). Since 23:45, AWS also rejects our access keys ([incident](incident_2026-12-26_aws_access.md)). Compute so far: **$0.79** for 8 jobs, calculated from billed seconds.

**Main result: the NO-GO is less certain than we reported.** On real evidence, the frozen blind rules name the right cause in only 2 of 4 cases. In the simulator they were right in 82% of private episodes.

| Case | Matches the simulator | What SageMaker showed | Blind rules on this evidence | Known fix worked |
|---|---|---|---|---|
| P1: data workers use up memory | **No** | `ClientError: Please use an instance type with more memory`; expected exit code 137 | **Wrong:** blame missing checkpoints, keep the 4 workers | Yes |
| P2: memory grows steadily | **No** | Same message; memory rises from 65% to 91% | **Wrong cause:** outside kill. The restart they choose does work | Yes |
| P3: hang | Yes | `MaxRuntimeExceeded`, idle GPU, 393 s without a log line | Right | Yes |
| P4: slow data loading | Yes | `MaxRuntimeExceeded`, low GPU use | Right | Yes |

The match criteria were fixed before launch in `configs/phase2b_pilot_criteria.json`.

> **Update, 2026-12-27:** the simulator now shows this evidence. The same rules were scored again on 20 new private scenarios and solved 18, so the NO-GO holds. See the [second round](phase2b_v2_results.md).

## Why the rules failed

- **P1:** the real Python traceback contains the word "checkpoint", and the rules search for that word first. The simulator has no tracebacks.
- **P2:** the rules have never seen AWS's message, so they fall back to a guess.

Both are easy to repair now that we have seen them. The point is that rules written in advance missed them. A person, or possibly a language model, would understand "use an instance type with more memory" without a prepared rule. We have not tested that.

## What this does and does not show

- It shows that simulated logs were too clean, and that this favoured the rules.
- It does **not** show that an agent would do better. None has been tested.
- Only the first diagnosis and correction were replayed. The rules might have recovered later in P1.
- Four cases, one run each. The replay was added after the results were seen.

## Next

1. Finish P5 to P9 once access is restored and the [refusals](aws_job_rejections_2026-12-26.md) are explained.
2. **Done, 2026-12-27:** correct the simulator, build a new private set and score the unchanged rules again. Our plan required this at 3 differing cases; we did it at 2 because of the replay.
