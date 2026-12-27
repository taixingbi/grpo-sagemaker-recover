# AWS refused new training jobs, 2026-12-26

**Update 2026-12-27: the account owner confirmed in the AWS console that the account is suspended.** That fits the first hypothesis below. We have no record that shows when the suspension began, so the link to these refusals is likely but not proven.

**Cause as known on December 26: not known.** AWS refused the same request four times over 47 minutes. Our records make the ordinary one-instance quota unlikely, but they do not show what limit was hit. Only the account owner or AWS Support can find out.

This was investigated from saved records and public documentation only. No AWS call was made. It is not part of the fault benchmark.

## What AWS returned

| | Value |
|---|---|
| Operation | `CreateTrainingJob` |
| Error code | `ResourceLimitExceeded` |
| Message | `Resource limits for this account have been exceeded. Please contact Customer Support for assistance.` |
| Times (EST) | 21:58:37, 21:59:19, 22:15:12, 22:45:14 |
| Request IDs, HTTP status | **Not recorded.** Our error text left them out. Fixed: the request ID is now part of every error message |
| Cost | $0; no job was created |

All four requests were for pilot case P5, first job.

## Confirmed

- Eight jobs with the same instance type, image and roles were accepted earlier that evening, the last at 21:47.
- The previous job was `Completed` at 21:58:14, 23 seconds before the first refusal. Earlier jobs started 21 to 25 seconds after the one before and were accepted.
- The refusal was still there 47 minutes after the last job ended. We saw no running job at our last successful check.
- The caller was signed in and allowed to submit: a sign-in or permission problem returns other codes.
- This message is not the usual quota message. [AWS's guide](https://docs.aws.amazon.com/sagemaker/latest/dg/notebook-auto-run-troubleshoot.html) shows one that names the quota: `The account-level service limit 'ml.m5.2xlarge for training job usage' is 0 Instances, with current utilization of ...`. We found no AWS page that explains our wording.

## Possible causes

| Hypothesis | For | Against | How to check |
|---|---|---|---|
| Limit or restriction on the whole account | The message speaks of the account and names no quota. All keys we used were rejected an hour later ([incident](incident_2026-12-26_aws_access.md)) | No notice seen; we cannot read account notices | Account email, Health Dashboard, Support Center |
| A usage limit over time, such as jobs or GPU hours per day | 59 project jobs in one day, then a sudden stop | We know of no such documented limit | AWS Support |
| Quota of 1 instance still in use | The error code is the one used for quotas | Wrong message; same 23-second gap worked before; lasted 47 minutes | Service Quotas, applied value and usage |
| A quota was lowered | Would explain a sudden change | Message names no quota | Service Quotas history |
| Fault in our request | | Same builder as the accepted jobs. A bad request normally returns `ValidationException` | Compare requests with AWS Support |

None of these is confirmed.

## Before resuming at P5

1. Access is restored by the account owner.
2. The owner or AWS Support has explained or lifted the limit.
3. A read-only check shows no running job.
4. Submit P5 once. **If it is refused again, stop.** Do not retry on a timer, and keep the request ID for AWS Support.

Our three timed retries on 2026-12-26 cost nothing, but they gave no new information either.
