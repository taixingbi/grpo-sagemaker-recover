# Validation results

Measured on 2026-12-26 unless marked otherwise.

## Local checks (`scripts/check.sh`, CPU only, about 20 seconds)

| Check | Result |
|---|---|
| Phase 0 tests | 10 passed |
| Operations tests, with mocked AWS | 37 passed |
| Training tests on CPU with a tiny model | 4 passed |
| Terraform format and validate; tflint | Pass |
| Secret scan (gitleaks) and privacy scan | Pass |
| Phase 0 pipeline rerun | Generated files unchanged |

The real model was also trained for 4 steps on CPU.

## Terraform

Plan: 11 to add, 0 to change, 0 to destroy. Apply: 11 added.

## SageMaker jobs

One ml.g4dn.xlarge each, submitted with the operator role.

| Job | Purpose | Result | Billed | Compute cost |
|---|---|---|---|---|
| `baseline-a1` | Full 200 steps | Completed; eval loss 2.05620 | 440 s | $0.090 |
| `resume-a1` | Stopped on purpose with `StopTrainingJob` | Stopped; checkpoint saved at step 87 | 374 s | $0.076 |
| `resume-a2` | Resume the same run | Resumed from step 87; completed; eval loss 2.05628 | 420 s | $0.086 |
| **Total** | | | **1,234 s** | **$0.25** |

Costs are billed seconds times the list price, not taken from an invoice.

The stop was an ordinary API call to test termination and resume. No fault was injected.

### What the jobs showed

- **Resume works.** The final eval loss differs from the uninterrupted run by 0.00009. Logged training losses agree to within 0.0002, except at step 90. That value averages only the 3 steps after the resume instead of 10.
- **GPU runs are close, not identical.** Two fresh runs with the same seed already differ by up to 0.0002 in logged loss. Recovery checks need a tolerance.
- **SIGTERM handling works.** A checkpoint was saved, hashed and uploaded within the 120-second allowance; the job spent 15 seconds in `Stopping`.
- **Model artifacts verify.** Every file hash matched in both completed runs.
- **A stopped job reports no failure reason or exit code,** although the script exits with 143. Only our own log event shows a clean save.

### Where the time goes

| Stage | baseline-a1 | resume-a1 | resume-a2 |
|---|---|---|---|
| Pending, not billed | 169 s | 199 s | 47 s |
| Downloading image and inputs | 282 s | 292 s | 298 s |
| Training | 136 s | 54 s | 101 s |
| Uploading | 22 s | 13 s | 22 s |

**Downloading takes 64% to 78% of billed time.** For recovery research, this fixed cost of about 5 minutes will dominate recovery latency and cost for small jobs. It should be reported separately from an agent's decision quality.

## Defects found and fixed

| Defect | Found by | Consequence if missed |
|---|---|---|
| Checkpoint manifests listed SageMaker's temporary `*.sagemaker-uploaded` files | First SageMaker job | **Every resume would have failed** as "incomplete checkpoint" |
| A batch with no trainable token gives a NaN loss | Local training test | A paid job could fail at random |
| Newer pyarrow is incompatible with the image's NumPy | Local smoke test | Local tests would not match the image |

The first could not be found by local or mocked tests. It is direct evidence that a local recovery environment must be validated against real SageMaker behavior.

## Not tested

Recovery from an unclean end (SIGKILL, instance loss), multiple GPUs, Spot interruption, `terraform destroy`, and deletion with `cleanup --yes` on real S3 (tested with mocks only).
