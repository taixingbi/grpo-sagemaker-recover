# Cost estimation

Prices are us-east-1 list prices from the AWS price list, read 2026-12-25. Tax excluded.

## Actual, Phase 1

| Item | Basis | Cost |
|---|---|---|
| GPU compute | 1,234 billed seconds at $0.736 per hour | $0.252 |
| Training volume | 30 GB for 0.34 h at $0.14 per GB-month | under $0.01 |
| S3 requests, logs (46 KB), metrics | | under $0.05 |
| **Total** | Calculated, not from an invoice | **about $0.30** |

That is 3% of the $10 target.

## Per job

| | Expected | Maximum |
|---|---|---|
| Runtime | 7 min | 30 min |
| Compute | $0.09 | $0.55 (corrected in Phase 2A: the runtime limit excludes download time) |

## Residual charges

| Item | Now | Ends |
|---|---|---|
| S3: 16.1 GB including old versions, at $0.023 per GB-month | $0.37 per month at most | Old versions after 7 days, runs after 30 days. Inputs (0.8 GB, $0.02 per month) stay until deleted |
| CloudWatch logs | Below $0.01 per month | Not automatic |
| IAM, budget, ended jobs | Free | - |
| ECR | None; the image is hosted by AWS | - |

Nothing runs between jobs. To stop storage charges now, use the [cleanup steps](../docs/runbook.md).

## Outlook

- **Phase 2A:** 30 single-GPU episodes with one failure and one recovery each, so two jobs, cost about **$5** at measured rates.
- **Checkpoint storage grows faster than expected.** Each run writes four 1.6 GB checkpoints, and versioning keeps deleted ones for a week. Thirty episodes could hold about 200 GB for a week, roughly $1. Clean up after each batch.
- **Warm pools** could avoid most of the 5-minute download between attempts, but idle time is billed and they change recovery behavior. Test before relying on them.

## Controls

| Control | Limits spending? |
|---|---|
| Runtime limit in the job and in IAM | Partly: download time and a delay of about two minutes come on top |
| Allowed instance type in IAM | Yes |
| Quota of one instance | Yes, at most $0.74 per hour |
| `submit --approve-usd` | Yes, per command |
| AWS budget ($10 per month) | **No.** Alerts only, delayed, and none are sent until an email is set |
| Limit across several jobs | Added in Phase 2A for its own controller. Still needed before an agent can submit jobs |
