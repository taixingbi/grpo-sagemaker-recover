# Phase 1 summary

Completed 2026-12-26.

**The platform works end to end.** A small language model was trained on SageMaker, stopped partway, resumed from a verified checkpoint, and reached the same result as an uninterrupted run. Three jobs cost about $0.25 in compute.

## Delivered

- Terraform stack: one bucket, two least-privilege roles, one budget. Deployed.
- SFT job on ml.g4dn.xlarge with SmolLM2-135M and Dolly 15k. Everything is pinned: image, model, data and packages.
- Reusable modules to submit, monitor, collect, verify, stop and clean up (`training/`, `monitoring/`, `scripts/sm.py`). AWS error codes and request IDs are kept.
- Checkpoints with integrity manifests, and automatic fallback to the newest valid one.
- A [SageMaker failure taxonomy](sagemaker_failure_taxonomy.md), separate from the public-data taxonomy.
- 51 tests, and one command for all local checks.

## Main findings

1. **Resume works on SageMaker,** within 0.00009 of the baseline eval loss.
2. **Mocks were not enough.** The first real job revealed SageMaker behavior that would have broken every resume. A local GRPO environment carries the same risk and must be checked against the real service.
3. **Start-up dominates recovery cost.** About 5 minutes of downloading is billed for every attempt, 64% to 78% of billed time.
4. **Some signals mislead.** `GPUMemoryUtilization` showed 92% while PyTorch used 8.5 of 16 GB. A stopped job reports no reason or exit code.

## Limitations

- One model, one seed, one GPU type, one resume. This shows feasibility, not reliability.
- The stop was clean. Recovery from SIGKILL or instance loss is untested.
- Most `FailureReason` texts in the taxonomy are unconfirmed until faults are injected.
- The ByteDance label method is still unverified; the Reflex full text was not accessible.
- Costs are calculated, not invoiced.

## Deviations from the brief

| Brief | What happened |
|---|---|
| Stop at the deployment gate | The owner approved AWS resources and paid jobs during the work. Both followed that approval |
| 8-hour window | The session spanned about 12 hours of clock time, including long pauses. Active time was not measured |
| Archive completed reports | Phase 0 reports stay in `reports/`, so existing links keep working |
| CloudWatch log configuration | Not managed, because the log group is shared across the account |

## Recommended next steps

1. Read the Reflex paper in a browser and answer the questions in the [dataset audit](dataset_audit.md).
2. Set a budget alert email.
3. Approve Phase 2A with a small set: out of memory, process kill, corrupt checkpoint, bad S3 path, timeout, plus no-fault controls. About $5 for 30 episodes.
4. Before Phase 4, add a narrower agent role without delete permission, and a spending limit across jobs.
