# Changelog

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
