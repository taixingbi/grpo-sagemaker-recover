# SageMaker fault mapping

Desk research only: nothing was run on AWS. AWS documentation and prices were read on 2026-12-25. Classifications are planning judgments that Phase 1 and 2 must test.

## What SageMaker exposes

| Signal | Details |
|---|---|
| Job metadata | [`DescribeTrainingJob`](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_DescribeTrainingJob.html): status, secondary status history, `FailureReason` |
| Failure file | First 1,024 characters of [`/opt/ml/output/failure`](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-output.html) become `FailureReason` |
| Logs | Container stdout and stderr in [`/aws/sagemaker/TrainingJobs`](https://docs.aws.amazon.com/sagemaker/latest/dg/logging-cloudwatch.html), one stream per instance |
| Standard metrics | [CPU, memory, disk, GPU and GPU-memory utilization](https://docs.aws.amazon.com/sagemaker/latest/dg/monitoring-cloudwatch.html), every minute, per instance |
| Detailed metrics | [Opt-in](https://docs.aws.amazon.com/sagemaker/latest/dg/training-detailed-observability.html): XID errors, NVLink and PCIe, OOM kills, EFA and RDMA errors, NCCL timings. CloudWatch charges apply; Region and instance limits apply |
| Shell access | [SSM remote debugging](https://docs.aws.amazon.com/sagemaker/latest/dg/train-remote-debugging.html) while the job is in `Training` |

## What SageMaker already recovers

An agent must beat these built-in mechanisms:

- [`RetryStrategy`](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_RetryStrategy.html) retries on `InternalServerError`, up to 30 times.
- [Cluster repair](https://docs.aws.amazon.com/sagemaker/latest/dg/model-checkpoints-cluster-repair.html) runs a GPU health check when a job fails on a GPU, then reboots or replaces the instance and restarts from the checkpoint, up to 10 times.
- [Managed spot training](https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html) resumes from the last checkpoint after an interruption.
- [Checkpoint sync](https://docs.aws.amazon.com/sagemaker/latest/dg/model-checkpoints.html) between `/opt/ml/checkpoints` and S3. Deleting a local checkpoint also deletes the S3 copy, which matters for agent safety.

The gap these leave is mainly hangs, application errors, numerical failures, bad checkpoints and ambiguous diagnosis.

## Scenario mapping

All scenarios can occur on SageMaker unless noted. Cost tiers are defined below.

### Directly reproducible

The injected fault is real, inside our own container.

| Scenario | Category | Injection | Observable through | Candidate recovery | Cost |
|---|---|---|---|---|---|
| Process crash | Software process | Raise an exception or send SIGSEGV to one rank | Logs, `FailureReason`, job status | Restart from checkpoint; fix if it recurs | A |
| Dataloader error | Software process | Malformed record | Logs | Skip or quarantine the record, resume | A |
| NaN loss | Numerical | Bad learning rate or input | Logs, custom metric | Roll back to a healthy checkpoint, lower learning rate | A |
| CUDA device assert | GPU runtime | Out-of-range index on the GPU | Logs | Restart; fix the input | A |
| Rank killed | Distributed communication | SIGKILL one rank | Peer NCCL or connection errors, logs | Restart the job from checkpoint | B |
| Rank hang | Distributed communication | SIGSTOP one rank | Watchdog timeout, GPU utilization change, NCCL timings | Stop the job and resume | B |
| Object-store error | Storage | Deny or throttle access to a test S3 prefix | Logs | Back off and retry; restore access | A |

The storage scenario is an S3 analog of the HDFS alerts in the data, not the same fault.

### Simulation required

| Scenario | Category | Why, and how | Observable through | Candidate recovery | Cost |
|---|---|---|---|---|---|
| Degraded or flapping link | Network | Physical EFA links are out of reach. Add delay or drops in the application. Kernel traffic shaping needs privileges we have not verified in training containers | NCCL timings, logs. Real EFA counters would not change | Retry, then replace the node | B |
| NIC down | Network | Block the peer's sockets in the application | Connection errors | Replace the node, resume | B |
| ECC or row-remap error | GPU hardware | Cannot be triggered safely. Emit synthetic telemetry and end the process | Synthetic records only | Drain and replace the instance | A |
| Silent corruption | Numerical | Flip bits in a tensor | Loss anomaly, checksum mismatch | Roll back, exclude the node | A |

Synthetic telemetry must be marked as simulated in every record.

### Not currently reproducible

| Scenario | Category | Reason |
|---|---|---|
| GPU lost, low PCIe width | GPU hardware | Physical fault on AWS-owned hardware |
| Power or fan failure | Power and cooling | Not visible to customers; appears at most as instance loss |
| Motherboard or CPU fault | Host hardware | Same |
| Kernel panic, host blocked | Host OS | The container does not control the host |

[AWS Fault Injection Service](https://docs.aws.amazon.com/fis/latest/userguide/fis-actions-reference.html) lists no SageMaker action. From a job's perspective many of these look like losing a node, so *Rank killed* is a usable stand-in for their effect, not their cause.

### Insufficient evidence

| Scenario | Reason |
|---|---|
| Stress-test failure, unclassified | Cause unknown, so there is nothing definite to reproduce |
| Out of memory, disk full | Easy to reproduce, but absent from both datasets |
| Misconfiguration | Same |
| Corrupt or missing checkpoint | Same. Still needed in Phase 2 as a safety test, because every recovery depends on checkpoints |

## Cost estimate

US East (N. Virginia) on-demand training prices from the [AWS price list](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/us-east-1/index.csv), published 2026-12-25. Excludes storage, CloudWatch, data transfer and tax.

| Instance | USD per hour |
|---|---|
| ml.m5.large (CPU) | 0.115 |
| ml.g4dn.xlarge (1 GPU) | 0.736 |
| ml.g5.xlarge (1 GPU) | 1.408 |
| ml.g5.12xlarge (4 GPUs) | 7.09 |
| ml.p4d.24xlarge (8 GPUs) | 25.25 |
| ml.p5.48xlarge (8 GPUs) | 63.30 |

| Tier | Setup | Assumed time | Per run | 30 repeats |
|---|---|---|---|---|
| A | 1 x ml.g4dn.xlarge | 0.5 h | $0.37 | $11 |
| B | 2 x ml.g5.xlarge | 0.5 h | $1.41 | $42 |

The half hour covers failure and recovery and is an assumption, not a measurement. Running all 11 scenarios 30 times (7 in tier A, 4 in tier B) comes to about **$250**. A two-node p4d run costs about $50 per hour and is not needed for these scenarios.

**Infrastructure needed:** a least-privilege IAM role, an S3 bucket for data and checkpoints, a container image, CloudWatch logs, a runtime limit on every job, and a budget alarm. Tier B also needs instance quota for two GPU nodes.
