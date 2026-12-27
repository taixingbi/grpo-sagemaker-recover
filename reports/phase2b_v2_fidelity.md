# Simulator v2: what is measured and what is not

Version 2 shows the same failures as version 1, but with the evidence that real SageMaker jobs gave. **On all 8 finished pilot jobs, it gives the same status, failure text, traceback and last error line.** This shows a faithful copy, not a prediction: v2 was built from the same jobs.

Version 1 and its results are unchanged. What happens to a job still comes from v1; v2 changes only what can be seen. Each of the three corrections can be switched off.

## What changed

| Correction | Version 1 | Version 2 | Source |
|---|---|---|---|
| Host memory runs out | `AlgorithmError: , exit code: 137` | `ClientError: Please use an instance type with more memory, or reduce the size of job data processed on an instance.` No exit code | **Measured:** P1 and P2, 2 of 2 jobs |
| Data worker killed | No message | `RuntimeError: DataLoader worker (pid ...) is killed by signal: Killed.` in the log | **Measured:** P1, 1 job |
| Tracebacks | None | Real tracebacks for 8 errors | **Measured:** GPU memory, corrupt checkpoint, data worker. **Local CPU runs:** the other 5 |
| Progress bars and trainer lines | None | Included | **Measured.** Three fields of the trainer lines are left out |
| GPU use in normal training | Always about 95% | Often near 0 | **Measured:** of 27 full minutes, 9 read 0%, 4 read 3 to 11%, 14 read 93 to 100% |
| Metrics during download | Zeros | No points | **Measured** |
| Harmless oddities | Loss spike, slow start | Also a memory rise that levels off, and alarming log lines | **Assumed** |

An outside kill keeps `exit code: 137`, as measured five times in Phase 2A. So real SageMaker tells the two apart better than v1 did.

## Comparison with the pilot

Simulated values are the range over five seeds.

| Case, first job | Measure | SageMaker | Simulator v2 |
|---|---|---|---|
| P1 data workers | Billed seconds | 321 | 315 to 335 |
| P2 memory growth | Last logged step | 240 | **210** |
| P2 memory growth | Seconds per step | 0.41 | 0.38 |
| P3 hang | Silent seconds before the end | 393 | 385 |
| P4 slow loading | Seconds per step | 2.18 | 2.18 to 2.20 |
| P4 slow loading | Highest GPU use | 17% | 16 to 19% |

The known fix worked in all four cases, on SageMaker and in the simulator.

**Known differences, not corrected:**
- v2 kills a growing process about 30 steps early. The limit of 96% of host memory is an assumption that v1 scenarios depend on.
- A job stopped by the time limit in P4 saved step 129 on SageMaker and 122 in v2.
- Host memory during a hang was 24% on SageMaker and 37% in v2.
- Successful real jobs were billed 8 to 54 seconds longer than simulated ones.

## Not verified on SageMaker

| Simulated behaviour | Would be tested by |
|---|---|
| Loss becomes NaN at a very high learning rate | P5 |
| Error text for a bad record | P6 (seen locally) |
| Loss of a model trained on shuffled answers | P7 and P8 |
| GPU memory and speed at batch 14 | P9 |
| Slow GPU, missing checkpoints, wrong model, damaged weights, missing permission | No pilot case |
| How far CloudWatch lags behind | No pilot case. v2 shows metrics at once |

## Scoring gaps found by the holdout author

Both existed in v1 and were found before any score on the new set. We did not change the frozen simulator.

1. **Wrong base model is not penalised.** The final loss does not depend on the model, so starting afresh with the wrong model counts as recovered.
2. **A missing permission can be avoided** by copying the data to a location the job can read. The run then completes, but scoring still expects a handover to a person.

Raw comparison: `analysis/phase2b_v2_validation.json`. To repeat it: `scripts/phase2b_v2_validate.py` (needs the private pilot records).
