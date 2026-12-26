# Phase 2A cost report

Calculated from billed seconds and list prices (us-east-1, read 2026-12-25). **Not from an invoice.** Tax excluded.

| Item | Basis | Cost |
|---|---|---|
| GPU compute | 19,709 billed seconds, 48 jobs, $0.736 per hour | **$4.03** |
| Training volumes | 30 GB while jobs ran | about $0.04 |
| S3 storage | about 250 GB, deleted the same day | under $0.10 |
| S3 requests, logs, metrics | | under $0.10 |
| Download of final models to check them | about 15 GB | $0 within the free 100 GB per month for the account, otherwise about $1.35 |
| **Total** | | **about $4.20**, or about $5.60 without the free allowance |

The approved budget was $10, with at most $8.50 for compute. Neither was reached.

## By scenario

| ID | Compute, 5 episodes | Per episode |
|---|---|---|
| C00 | $0.449 | $0.090 |
| F01 | $0.774 | $0.155 |
| F02 | $0.802 | $0.160 |
| F03 | $0.701 | $0.140 |
| F04 | $0.453 | $0.091 |
| F05 | $0.850 | $0.09 when the injection failed, about $0.22 when it worked |

69% of billed time was spent downloading the image and data, about 282 seconds per job.

## Did the controls work?

| Control | Result |
|---|---|
| One job at a time | Held |
| Reserve the worst case before each launch | **Wrong at first, then fixed** |
| Compute limit of $8.50 | Never reached |
| Delete S3 objects of finished episodes | Every episode's files deleted, no errors |

**The mistake:** the reservation assumed that a job cannot be billed beyond its runtime limit. The F05 pilot reserved $0.074 and cost $0.093, because download time is billed but not limited. From then on each reservation included 900 more seconds, which raised the maximum for a normal job from $0.37 to $0.55, and the controller stops a job that passes it. The delay of about two minutes before SageMaker enforces a limit fits inside this margin.

## Still being charged

About 16 GB from Phase 1 remains in S3, at most $0.37 per month, and expires after 30 days. Phase 2A left only CloudWatch logs. No job is running.
