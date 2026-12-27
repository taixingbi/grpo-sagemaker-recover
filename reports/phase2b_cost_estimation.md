# Phase 2B cost estimation

| | Amount | Kind |
|---|---|---|
| Phase 2B compute so far | **$0.79** | 8 pilot jobs, calculated from billed seconds |
| Cloud pilot, expected | **about $1.50** | Estimate |
| Cloud pilot, worst case | **$8.57** | Calculated limit |
| Budget | **$10** | Approved 2026-12-26 |

## Cloud pilot

| Item | Basis | Expected | Worst case |
|---|---|---|---|
| Compute | 6,690 s expected at $0.736 per hour; the worst case has every job run to its limit | $1.37 | $7.07 |
| Training volumes | 30 GB while jobs run | $0.02 | |
| S3 storage and requests | Checkpoints deleted after each case | under $0.05 | |
| Logs and metrics | | under $0.05 | |
| Download to check final models | About 5 GB; free within the monthly allowance, otherwise $0.09 per GB | $0 to $0.45 | |
| All non-compute items | Fixed allowance | | $1.50 |
| **Total** | | **about $1.50 to $1.95** | **$8.57** |

- **Compute stops at $8.50,** so the total stays within $10 even if the estimates are wrong.
- **Why the worst case is so much higher:** each reservation assumes the full runtime limit plus 900 seconds for download and late stopping. In Phase 2A the actual compute cost was $4.03 for 48 jobs.
- Prices are for us-east-1, read on 2026-12-25 for Phase 1, without tax.

## Cost of each approach

| Approach | Cost per private episode | Basis |
|---|---|---|
| Five text checks | $0.20 | Simulated |
| Blind rules | $0.18 | Simulated |
| Informed rules | $0.13 | Simulated |

These are training costs inside the simulator. Rules add nothing. A model agent would add its own running cost, which we have not estimated.

## Still being charged

About 16 GB from Phase 1 remains in S3, at most $0.37 per month. It expires 30 days after creation.
