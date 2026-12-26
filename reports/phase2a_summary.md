# Phase 2A summary

**Question:** what do five common training failures look like on SageMaker, and does a known fix really recover the run?

**Answer:** 23 of 25 injected faults worked, and all 23 were followed by a verified recovery. The run took one day and about $4.20.

| Fault | Worked | Recovered | Median time to new progress |
|---|---|---|---|
| Out of memory | 5 of 5 | 5 | 378 s |
| Process killed | 5 of 5 | 5 | 424 s |
| Corrupted checkpoint | 5 of 5 | 5 | 399 s |
| Invalid S3 path | 5 of 5 | 5 | 366 s |
| Runtime limit too short | 3 of 5 | 3 | 587 s |

Five control runs without a fault all completed.

## What we learned

1. **Waiting for AWS dominates.** Start-up and download take about 5 to 6 minutes of each recovery. Regaining progress takes under a minute.
2. **Good evidence needs good training code.** Our script records its own errors and checks hashes. Without that, a corrupted checkpoint would be invisible by file size, and a killed process leaves only exit code 137.
3. **SageMaker enforces the runtime limit about two minutes late,** and does not count download time. The limit is not an exact control on spending.
4. **These faults are easy to identify.** Five text checks on the first attempt (API error, `OutOfMemoryError`, `CheckpointError`, `MaxRuntimeExceeded`, exit code 137) identify all 28 valid episodes. An agent has nothing to add on this set.

## Limitations

- The recovery action was chosen knowing the true cause. This is not a test of diagnosis.
- Five or fewer repetitions per fault, on one small model, one GPU type and one day.
- The timeout fault failed twice before it worked. It has 3 valid episodes, a longer run, and no matching control.
- All faults are software or configuration faults. Nothing here covers hardware or multi-GPU failures.
- Costs are calculated, not invoiced.

## Before Phase 2B

Phase 2B has not started and needs approval. We recommend making the dataset harder first:

- several causes behind the same symptom, for example exit code 137 from a kill and from memory pressure
- faults where the obvious fix fails
- harmless warnings in healthy runs
- labels kept outside the public repository

## Reports

[Design](phase2a_experiment_design.md) · [Fault injection](phase2a_fault_injection_results.md) · [Recovery](phase2a_recovery_results.md) · [Dataset audit](phase2a_dataset_audit.md) · [Cost](phase2a_cost_report.md)
