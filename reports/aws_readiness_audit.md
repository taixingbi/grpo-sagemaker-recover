# AWS readiness audit

Checked 2026-12-25 in us-east-1 with a session restricted to AWS's `ReadOnlyAccess` policy. Account identifiers and the names of unrelated resources are omitted on purpose.

## Result

**Ready for a single-GPU training job.** No quota increase was needed or requested.

## Quotas

Applied quotas, in instances. A quota is permission to ask for an instance. **It does not mean one is available.**

| Instance | Training jobs | Spot training | Warm pool |
|---|---|---|---|
| ml.g4dn.xlarge | 1 | 1 | 1 |
| ml.g5.xlarge | 1 | 1 | 1 |
| ml.g5.12xlarge (4 GPUs) | 1 | 1 | 1 |
| ml.g6.xlarge | 1 | 1 | 1 |
| ml.g5.48xlarge, ml.p4d.24xlarge, ml.p5.48xlarge | 0 | 0 | 0 |

Account-wide limits: 20 instances across training jobs, 10 across spot jobs, and a 5-day maximum runtime.

**For later phases:** one instance per type means two-node experiments need a quota increase. A single ml.g5.12xlarge offers four GPUs in one node within the current quota, which is enough for rank-hang and rank-kill scenarios.

## Regional availability

EC2 lists g4dn.xlarge, g5.xlarge and g6.xlarge in five us-east-1 zones (a, b, c, d, f). This shows where the types are offered. It says nothing about free capacity, and SageMaker capacity is managed separately. AWS exposes no free-capacity figure for on-demand SageMaker training.

## Existing infrastructure

| Item | Finding | Decision |
|---|---|---|
| Training jobs, endpoints, notebooks, domains, HyperPod clusters | None in the Region | No conflict |
| SageMaker execution role of another project | Exists | Not reused; not modified |
| S3 buckets and ECR repositories of other projects | Exist | Not reused; not modified |
| Log group `/aws/sagemaker/TrainingJobs` | Did not exist | Created by SageMaker with the first job |
| AWS Budgets | Two, for other projects | Not modified |
| Account-level S3 public access block | Not set | Outside our scope. Our bucket sets its own. Worth enabling |

## Identities

| Identity | Use |
|---|---|
| `research-user` | Could not call SageMaker, S3, ECR or quotas. Now allowed to assume the operator role |
| Operator role (new) | Submits and inspects jobs, within limits |
| Administrator role | `terraform apply` and `destroy` only |
| Default profile | Notes in a related project describe it as the root user. **Not to be used.** Two rejected read-only requests used it by mistake on 2026-12-26 ([incident](incident_2026-12-26_aws_access.md)) |

## Container access

The pinned image is readable from the account: 13.6 GB compressed, linux/amd64.
