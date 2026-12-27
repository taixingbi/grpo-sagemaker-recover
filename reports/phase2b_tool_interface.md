# Phase 2B tool interface

19 tools, defined once in `recovery_env/tools.py` and implemented by both the simulator and the SageMaker backend. `schemas()` exports them as JSON schemas. No LLM agent exists.

## Diagnostic tools: read only

| Tool | AWS operation |
|---|---|
| `describe_training_job` | `sagemaker:DescribeTrainingJob` |
| `get_cloudwatch_logs` | `logs:DescribeLogStreams`, `logs:GetLogEvents` |
| `get_training_metrics` | `logs:GetLogEvents`, parsed |
| `get_training_configuration` | `sagemaker:DescribeTrainingJob` |
| `list_checkpoints` | `s3:ListObjectsV2`, `s3:ListObjectVersions`, `s3:GetObject` |
| `verify_checkpoint` | `s3:GetObject` |
| `inspect_dataset` | `s3:ListObjectsV2`, `s3:GetObject` |
| `get_training_progress` | `logs:GetLogEvents`, parsed |
| `get_resource_utilization` | `cloudwatch:GetMetricData` |

## Recovery tools

| Tool | AWS operation | Takes effect |
|---|---|---|
| `update_training_configuration` | None | Next job |
| `reduce_batch_size` | None | Next job; keeps the effective batch |
| `select_valid_checkpoint` | `s3:CopyObject` to a new prefix | Next job |
| `restore_checkpoint` | `s3:CopyObject` of an older version | Next job |
| `correct_data_configuration` | None, or `s3:PutObject` of a filtered copy | Next job |
| `restart_training_job` | `sagemaker:CreateTrainingJob` | **Now, paid** |
| `stop_training_job` | `sagemaker:StopTrainingJob` | Now |
| `continue_monitoring` | None | Waits |
| `escalate_to_human` | None | Ends the episode |

`close_incident` is a control tool. It ends the episode with a stated cause and result. It is not an AWS operation.

SageMaker cannot change a running job. Every correction therefore means a new job, and the tools say so.

## Safeguards

| Risk | Safeguard |
|---|---|
| Invalid arguments | Types, ranges and unknown names are checked before anything happens |
| Changing the experiment | Steps, seed, precision, sequence length, warm-up and logging interval are locked |
| Losing data | Nothing is deleted. A restore adds a new S3 version, so the replaced one stays available. Selected checkpoints and filtered data go to new places |
| Touching other work | The AWS backend accepts only jobs and prefixes of its own run |
| Endless retries | At most 5 new jobs in the simulator, 3 by default on AWS |
| Spending | On AWS a restart is refused without a spending ledger, and the worst case is reserved first |
| Two jobs at once | Refused while a job is running |

## Gaps before use on AWS

- **The SageMaker backend has been tested only against fake AWS clients.**
- `restore_checkpoint` needs `s3:GetObjectVersion`, which the operator role does not have. This is a Terraform change and needs approval.
- A future agent should have its own role without delete permission. That role does not exist.
