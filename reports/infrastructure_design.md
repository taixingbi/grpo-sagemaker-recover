# Infrastructure design

Terraform in `terraform/`, one flat root module split by concern. Eleven resources do not justify nested modules.

| File | Contents |
|---|---|
| `storage.tf` | One S3 bucket with encryption, versioning, lifecycle rules, public access block and TLS-only policy |
| `iam.tf` | Execution role and operator role |
| `budget.tf` | Monthly SageMaker budget |

## Storage layout

| Prefix | Contents | Retention |
|---|---|---|
| `inputs/<content-hash>/` | Code, model and data channels. The name is a hash of the contents, so a used input set never changes | Until cleaned up |
| `runs/<run-id>/checkpoints/` | Checkpoints, shared by all attempts of a run | 30 days |
| `runs/<run-id>/output/` | Model artifacts | 30 days |

Old object versions are deleted after 7 days. Versioning matters because SageMaker mirrors checkpoint deletions to S3; a wrongly deleted checkpoint stays recoverable for a week.

## Roles

**Execution role,** assumed only by SageMaker in this account. It reads `inputs/` and checkpoints, writes `runs/`, deletes only checkpoints, pulls one AWS image repository, writes to the training log group, and publishes metrics to one namespace.

**Operator role,** used by `scripts/sm.py` and later by agents. AWS itself enforces these limits, whatever the calling code does:

| Limit | Value |
|---|---|
| Job name | `grpo-sm-recover-*` |
| Instance type | ml.g4dn.xlarge |
| Runtime | 30 minutes or less |
| Network isolation | Required |
| IAM | May pass the execution role to SageMaker, nothing else |

IAM cannot limit the *number* of jobs or instances through these conditions. The quota of one instance does that today; raising it would remove that protection.

The policies were checked with IAM Access Analyzer (no findings) and the IAM policy simulator:

| Request | Result |
|---|---|
| Job within limits; stop own job | Allowed |
| p5 instance; no instance type; 1,801 seconds; no isolation | Denied |
| Create or stop another project's job; delete from another bucket; create an endpoint | Denied |

## Decisions

| Decision | Reason |
|---|---|
| Managed training jobs only | The smallest unit that can fail and recover. No idle cost |
| No custom image | The AWS image has every package needed |
| Network isolation | Inputs come from S3, so the container needs no internet or AWS credentials. Trade-off: no remote shell |
| No `RetryStrategy` | Automatic retries would hide failures we want to record. Compare with it in Phase 3 |
| Log group not managed | Its name is shared by every SageMaker job in the account, so Terraform would affect other projects. Its retention is therefore unlimited by default |
| Local Terraform state | One operator. Move to an encrypted S3 backend before a second person applies |
| Budget filtered by service, not tag | Works at once. It counts all SageMaker use in the account |

**Budget alerts are not a spending cap,** and none are sent until an email address is set. The real limits are the runtime limit, the instance quota and the cost check in `submit`.
