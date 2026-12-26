# Phase 2A fault injection results

What each injected fault looked like on SageMaker. Method: [experiment design](phase2a_experiment_design.md). Per-episode records: [datasets/phase2a](../datasets/phase2a).

All faults are software, data or configuration faults that we caused. **None is a hardware failure.**

## Injections

| ID | Fault | Episodes | Worked | Evidence required |
|---|---|---|---|---|
| C00 | None (control) | 5 | 5 | Job completed |
| F01 | CUDA out of memory | 5 | 5 | `OutOfMemoryError` from the container |
| F02 | Process killed abruptly | 5 | 5 | Exit code 137 and no error record |
| F03 | Corrupted checkpoint | 5 | 5 | `CheckpointError` after a hash mismatch |
| F04 | Invalid S3 input path | 5 | 5 | API rejection that names S3 |
| F05 | Runtime limit too short | 5 | **3** | `MaxRuntimeExceeded` |

23 of 25 fault injections worked. Both failures were F05 and stay in the dataset.

## What SageMaker reports

| ID | Status | `FailureReason` | Exit code | Billed before failure, median |
|---|---|---|---|---|
| F01 | `Failed` | `AlgorithmError: {"error_type": "OutOfMemoryError", "phase": "train", "step": 0, "message": "CUDA out of memory. ..."}, exit code: 1` | 1 | 320 s |
| F02 | `Failed` | `AlgorithmError: , exit code: 137` | 137 | 365 s |
| F03 | `Failed` | `AlgorithmError: {"error_type": "CheckpointError", "phase": "resume_check", ... "no valid checkpoint among ['checkpoint-150']"}, exit code: 1` | 1 | 315 s |
| F04 | No job exists | `ValidationException`: `No S3 objects found under S3 URL ...` | - | 0 s |
| F05 | `Stopped`, `MaxRuntimeExceeded` | Empty | None | 607 s |

The JSON inside `FailureReason` comes from our training script, which writes `/opt/ml/output/failure`. A script that does not write this file would give less detail.

## Findings

1. **An abrupt kill leaves almost nothing.** The logs stop in the middle of training and the reason is empty apart from the exit code. Code 137 means SIGKILL. It does not say who sent it, so it cannot separate our kill from, for example, the host running out of memory.
2. **File sizes do not reveal a corrupted checkpoint.** The damaged file had the right name and size in all five episodes. Only the hash check found it.
3. **A wrong S3 path costs nothing.** SageMaker checks the prefix when the job is submitted. This covers an empty prefix only; a prefix with the wrong files in it was not tested.
4. **The runtime limit is not prompt.** With a limit of 180 seconds, SageMaker began to stop the jobs 301 to 302 seconds after the `Training` stage started. The two shorter jobs, with limits of 360 and 80 seconds, finished training in 136 and 131 seconds and were never stopped. AWS documentation does not mention such a delay. We measured only this one instance type and Region.
5. **A runtime limit is therefore not an exact spending limit.** The time before `Training`, about 282 seconds per job, was billed too.

## F05: what went wrong

| Episode | Limit | Steps | Result |
|---|---|---|---|
| `69d29c5870` | 360 s | 200 | Completed. Injection failed |
| `3b302bebdd` | 80 s | 200 | Completed. Injection failed |
| `b6810e759f`, `5ca501a1ac`, `2738db46b4` | 180 s | 800 | Stopped by the limit |

The design allowed one correction per fault. The first one failed, and the second was approved by the project owner before it ran. F05 therefore has fewer valid episodes than the other faults, and its valid episodes use a longer run than the controls.
