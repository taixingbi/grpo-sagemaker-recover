# Changelog

## Phase 3 - 2026-12-27

- Added a feasibility study of failures in distributed training: eight reports. Decision: CONDITIONAL GO for one small evaluation of diagnosis, NO-GO for localization, recovery decisions, an agent, SFT and GRPO.
- Added CPU baselines on public data: fault localization on the ByteDance trace with an upper limit for any method, first-failure and slowdown rules on the BLOOM log, and repeat faults in the StepFun trace.
- No distributed job, AWS call or GPU was used. Earlier results are unchanged.

## Phase 2C - 2026-12-27

- Added simulator version 3, 28 public and 62 private scenarios in six tracks, and generic rules (B3). Versions 1 and 2, their results and the older rules are unchanged.
- Added an interface that lets any MCP-capable agent work on the scenarios, and ran Claude Opus 5.6 through it. It ties with B3 at 59 of 62. Decision: NO-GO.
- Changed: AWS sign-in accepts only the operator session set up by our scripts. `configs/aws_hold.txt` blocks AWS while the account is suspended.
- Fixed: `scripts/operator_profile.sh` had no failure handling.
- Commit `3a0075a` was pushed with one failing test, because its exit code was hidden. The next commit fixed the test.

## Phase 2B, second round - 2026-12-27

- Added simulator version 2 (`recovery_env/v2.py`) with real SageMaker messages, tracebacks, progress bars and metric noise, 8 public and 20 private scenarios. Version 1 and its results are unchanged.
- Added revised rules. They solve all 20 new private scenarios; the unchanged blind rules solve 18. The NO-GO holds.
- Added tests of single corrections and of other error wordings, and a replay of both rule sets on the real pilot evidence.
- Added two reports on real AWS problems: refused jobs and rejected access keys.
- Fixed: after a failed sign-in, `scripts/env.sh` let AWS tools fall back to the `default` profile. Two read-only requests were sent that way and rejected.
- Fixed: AWS error messages now include the request ID.

## Phase 2B, local part - 2026-12-26

- Added a simulated recovery environment (`recovery_env/`), 18 public and 12 private scenarios, 19 tools, and the same tools for AWS.
- Added five baselines. Rules written without seeing the private set solve 11 of its 12 scenarios, so the recommendation is NO-GO for agent training on this benchmark.
- Reproduced 9 failure types locally with the real training script. `training/train.py` has four new settings; defaults behave as before.
- Added the simulated dataset, nine reports, a decision log and a cloud pilot that has not been run.
- Fixed: a job without a reported billed time would have been recorded as $0. No past result was affected.
- Ran 8 jobs of the cloud pilot (4 of 9 cases, $0.79) before AWS refused new jobs. The blind rules misread 2 of 4 real failures, so the NO-GO is provisional.
- Fixed: a retry after a rejected request was not reserved in the ledger.

## Phase 2A - 2026-12-26

- Added the fault injection benchmark (`injection/`, `scripts/phase2a.py`), a spending ledger across jobs, and a common entry point for training.
- Ran 30 episodes in 48 SageMaker jobs. Added the dataset and six Phase 2A reports.
- The timeout injection failed twice and was corrected twice. Both failed episodes are kept.
- Fixed: the maximum cost per job ignored download time. It is $0.55, not $0.37.
- SageMaker taxonomy: added the messages observed for five failures.

## Phase 1 - 2026-12-26

- Added the Terraform stack, SFT workload, operations modules, `scripts/sm.py` and local checks.
- Added the SageMaker failure taxonomy and eight other Phase 1 reports, a runbook and GRPO environment notes.
- Ran three SageMaker jobs: a baseline, a deliberate stop, and a resume.
- Fixed: SageMaker upload markers were recorded in checkpoint manifests, which would have blocked every resume.
- Fixed: examples with no trainable token could produce a NaN loss.
- Dataset audit: added open questions about the ByteDance labels. Phase 0 results are unchanged.
- `scripts/run_all.sh` now runs only the Phase 0 tests; use `scripts/check.sh` for all tests.

## Phase 0 - 2026-12-25

- Audited and analyzed the ByteDance and StepFun datasets.
- Added the failure taxonomy, SageMaker fault mapping and GRPO feasibility study.
