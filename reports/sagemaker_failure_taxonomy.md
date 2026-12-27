# SageMaker-specific failure taxonomy

This is taxonomy **B**: failures documented by AWS or implied by how the platform works. It is separate from taxonomy A in [failure_taxonomy.md](failure_taxonomy.md), which is built from public incident data. **B has no frequencies.** Do not combine the two.

Phase 2A reproduced five of these failures. See [observed messages](#observed-in-phase-2a).

## Evidence

| Mark | Meaning |
|---|---|
| **D** | Documented by AWS; source linked |
| **P** | Inferred from documented platform behavior; exact error text not confirmed |
| **O** | Observed in this project; see [validation_results.md](validation_results.md) and [Phase 2A](phase2a_fault_injection_results.md) |

AWS's knowledge-center page on training job errors returned HTTP 403, so its content is not used. Exact `FailureReason` strings are confirmed only for the failures observed in Phases 2A and 2B, listed below.

## Where a failure appears

Knowing the stage narrows the cause before reading any log.

| Stage | Seen in | Container logs? |
|---|---|---|
| Request rejected | API error code and request ID; no job exists | No |
| Before training | Job is `Failed`; secondary status history shows the stage | No. AWS lists a wrong image or S3 location as [typical reasons for missing logs](https://docs.aws.amazon.com/sagemaker/latest/dg/common-info-all-sagemaker-models-logs.html) |
| During training | `FailureReason`, logs, metrics | Yes |
| Stopped by a limit | `MaxRuntimeExceeded`, `MaxWaitTimeExceeded`, `Interrupted` | Yes, up to that point |

## Categories

All categories can be examined with `DescribeTrainingJob`. "Logs" means the CloudWatch group `/aws/sagemaker/TrainingJobs`. Costs use ml.g4dn.xlarge at $0.736 per hour and assume 5 to 10 minutes of billed time where a container starts.

| Failure | Evidence | Symptoms | Possible root causes | Recovery actions | Customer can fix | Safe to reproduce | Cost per run |
|---|---|---|---|---|---|---|---|
| CUDA out of memory | [D](https://docs.aws.amazon.com/sagemaker/latest/dg/distributed-troubleshooting-model-parallel.html) | Logs, failure record, high `GPUMemoryUtilization` | Batch or sequence too large, leak, fragmentation | Smaller batch with gradient accumulation, larger GPU; resume | Yes | Yes, directly | ~$0.10 |
| Container startup failure | P | Fails before the first log event | Wrong entry point, missing code channel, GPU driver mismatch | Fix the request, resubmit | Yes | Yes, directly | ~$0.05 |
| Dependency or package error | O (locally) | `ImportError` in logs, phase `import` | Version conflict, missing package | Pin versions, rebuild | Yes | Yes, directly | ~$0.05 |
| Invalid training configuration | [D](https://docs.aws.amazon.com/sagemaker/latest/dg/common-info-all-sagemaker-models-logs.html) | `ValidationException` from the API, or `ValueError` in logs | Bad type, range or name | Correct the value. Most are caught locally at no cost | Yes | Yes, directly | $0 to $0.05 |
| S3 input or output error | [D](https://docs.aws.amazon.com/sagemaker/latest/dg/common-info-all-sagemaker-models-logs.html) for a wrong location | O: an empty prefix is rejected by the API. Other cases fail in `Downloading` or `Uploading` | Wrong prefix, deleted object, missing permission | Correct the path or policy | Yes | Yes, in our own prefix | ~$0 to $0.05 |
| IAM permission error | [D](https://docs.aws.amazon.com/sagemaker/latest/APIReference/CommonErrors.html) | `AccessDeniedException` (HTTP 403), or a failure during download | Caller lacks the action or `iam:PassRole`; execution role lacks S3, ECR or logs | A person changes the policy. **Never an agent** | Yes, by an administrator | Yes, with a dedicated restricted role | ~$0 |
| ECR image access error | P | Fails before container start, no logs | Wrong digest or Region, missing pull permission | Correct the URI or policy | Yes | Yes, directly | ~$0 |
| Checkpoint failure | [D](https://docs.aws.amazon.com/sagemaker/latest/dg/distributed-troubleshooting-model-parallel.html) for large uploads; O locally for corruption | `CheckpointError`, failed verification, missing manifest | Partial upload, corruption, deletion mirrored to S3, changed code | Use an older valid checkpoint; restore an S3 version | Usually | Yes, on copies | ~$0.05 |
| Process termination | [D](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-signal-success-failure.html) for exit codes | Non-zero exit code; may leave no failure record after SIGKILL | Host out of memory, crash, external kill | Resume from checkpoint; investigate if repeated | Usually | Yes, directly | ~$0.10 |
| Training job timeout | [D](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_StoppingCondition.html) | `MaxRuntimeExceeded`; SIGTERM, then 120 seconds | Limit too low, slow training, hang | Resume; raise the limit only within the approved budget | Yes | Yes, directly | ~$0.10 |
| Quota exceeded | [D](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_CreateTrainingJob.html) | `ResourceLimitExceeded` (HTTP 400) from the API | Quota is 0 or already in use | Wait, use another allowed type, or a person requests an increase | Partly | Yes, by requesting a type with quota 0 | $0 |
| Insufficient GPU capacity | [D](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_StoppingCondition.html) for pending limits; error text P | Long pending or failed start | AWS has no free instances | Wait and retry, other type or Region | No, only work around | **Simulation only** | $0 |
| Distributed communication error | [D](https://docs.aws.amazon.com/sagemaker/latest/dg/distributed-troubleshooting-data-parallel.html) | NCCL error, stall, low GPU utilization | Dead peer, security group, unequal batches, out of memory | Restart all ranks from checkpoint | Usually | Needs two nodes or GPUs; outside Phase 1 | ~$0.50 |
| GPU hardware fault | [D](https://docs.aws.amazon.com/sagemaker/latest/dg/model-checkpoints-cluster-repair.html) | Uncorrectable ECC error, "Repairing training cluster due to hardware failure" | Physical defect | SageMaker repairs and restarts by itself; report the job to AWS | No | **Simulation only.** Must be labelled simulated, never presented as a physical fault | $0 locally |
| AWS internal error | [D](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_RetryStrategy.html) | `InternalServerError` | Service side | `RetryStrategy`, or resubmit | No | **Simulation only** | $0 locally |

## Observed in Phase 2A

| Failure | Status | Message |
|---|---|---|
| CUDA out of memory | `Failed` | `AlgorithmError: {"error_type": "OutOfMemoryError", ...}, exit code: 1` |
| Process termination by SIGKILL | `Failed` | `AlgorithmError: , exit code: 137` |
| Corrupted checkpoint | `Failed` | `AlgorithmError: {"error_type": "CheckpointError", ...}, exit code: 1` |
| Empty S3 input prefix | No job | `ValidationException`: `No S3 objects found under S3 URL ...` |
| Training job timeout | `Stopped`, `MaxRuntimeExceeded` | Empty `FailureReason` |

## Observed in the Phase 2B pilot

| Failure | Status | Message |
|---|---|---|
| Host memory exhausted, by data workers or by steady growth | `Failed` | `ClientError: Please use an instance type with more memory, or reduce the size of job data processed on an instance.` No exit code |
| Training hangs | `Stopped`, `MaxRuntimeExceeded` | Empty `FailureReason` |
| Slow data loading | `Stopped`, `MaxRuntimeExceeded` | Empty `FailureReason` |
| Account limit, unplanned | No job | `ResourceLimitExceeded`: `Resource limits for this account have been exceeded. Please contact Customer Support for assistance.` Cause unknown; see [investigation](aws_job_rejections_2026-12-26.md) |

The JSON part in `AlgorithmError` messages is written by our training script. SageMaker began to stop timed-out jobs about two minutes after their limit, measured from the start of the `Training` stage.

## Misleading symptoms

These are the cases where diagnosis is worth studying, because the message alone points the wrong way.

- **NCCL error caused by memory.** AWS notes that an NCCL "unhandled system error" [might be due to a process running out of GPU memory](https://docs.aws.amazon.com/sagemaker/latest/dg/distributed-troubleshooting-model-parallel.html). This fits the ByteDance data, where communication alerts did not locate the faulty node.
- **`InternalServerError` caused by the customer's checkpoint.** AWS documents this for very large checkpoint uploads. A blind retry repeats the failure.
- **Quota and capacity look alike** but need different actions: a quota needs a person, capacity needs time or another type.
- **A hang produces no error.** Only the timeout reveals it, unless progress is monitored.
- **SIGKILL leaves no failure record,** so an absent record is itself evidence.

## How the tools record this

`monitoring/jobs.py` reports `reported_class`, `exit_code`, `container_record` and `ended_during`. These are observations. The code never names a root cause; that is the task of the Phase 3 baseline and later agents.
