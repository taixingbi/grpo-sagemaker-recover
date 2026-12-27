# Incident: AWS stopped accepting our access keys, 2026-12-26

**Status: open.** Cloud work is stopped until the account owner restores access. This is a real operational incident. It is **not** one of the benchmark's injected faults, and it appears in no dataset or score.

## Summary

Between 22:45 and 23:45 EST, AWS stopped accepting the `research-user` key. No job was running, and no data or money was lost. The cause is unknown.

**We also made a mistake.** After the sign-in failed, our script sent two read-only requests with the `default` profile, which this project must never use. AWS rejected both. The script is fixed.

## Timeline (EST)

| Time | Event |
|---|---|
| 21:58 | Last pilot job completes. AWS starts refusing new jobs ([separate investigation](aws_job_rejections_2026-12-26.md)) |
| 22:45:14 | Last request that AWS accepted as signed in. The job itself was refused |
| 23:45:14 | `AssumeRole` with `research-user`: `InvalidClientTokenId` |
| 23:45:17 | `DescribeTrainingJob`: `UnrecognizedClientException`, **sent with the `default` profile** |
| about 23:45:24 | `ListTrainingJobs`: same error, **again with the `default` profile** |
| about 23:45:30 | `GetCallerIdentity` with `research-user`: `InvalidClientTokenId`. All cloud work stopped |

Every message was `The security token included in the request is invalid.`

## Confirmed

- AWS did not recognise the `research-user` key in either service we tried. This is a failed sign-in, not a missing permission.
- The credential files on this computer had not changed since December 5.
- After the failed `AssumeRole`, the old script left empty keys and no profile. An offline test shows that the AWS library then picks the `default` profile.
- The key in the `default` profile was rejected too.

## Not confirmed

| Hypothesis | For | Against or missing |
|---|---|---|
| The whole account is restricted or suspended | Two different keys were rejected within seconds. New jobs were refused beforehand | We do not know whether the `default` key ever worked. No public source confirms this error for a suspended account |
| The owner or AWS deactivated the keys, for example after a security alert | Fits both rejections | No notice seen |
| Only the `research-user` key was deactivated or deleted | Fits the error exactly | Does not explain the `default` key, unless that one was already invalid |

## Impact

- Pilot cases P5 to P9 are not run. P1 to P4 and their evidence are intact.
- We cannot check AWS for running jobs or remaining files. All accepted jobs had ended before the incident.
- A few small P5 code files, and about 16 GB from Phase 1, are still in S3.

## Our mistake and the fix

| Problem | Fix |
|---|---|
| `scripts/env.sh` ignored a failed `AssumeRole` and removed the profile | It now stops, exports nothing and keeps the chosen profile |
| Nothing checked which identity was used | The project's AWS client refuses any key without a role session |
| Timed retries ran without a person watching | After a refusal, stop and report |

Tests cover the first two. We first told the owner that no other profile had been used. That was wrong and has been corrected.

## What the owner should check

1. AWS email, Health Dashboard and Support Center for a security, billing or account notice.
2. IAM: whether the `research-user` key exists and is active. In CloudTrail, who changed it.
3. The `default` profile: if it holds root keys, as notes in another project say, delete them. AWS advises against root access keys.
4. New keys belong in the local AWS profile, never in chat or in this repository.
