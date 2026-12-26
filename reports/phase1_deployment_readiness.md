# Phase 1 deployment readiness

**Status: deployed and validated.** The brief set an approval gate before `terraform apply` and paid jobs. The project owner approved both on 2026-12-25 during the work, before either was executed.

Limits applied to that approval: this stack only, under $10 in total, one ml.g4dn.xlarge at a time, no fault injection, no quota requests.

| Check | Status |
|---|---|
| Region and instance | us-east-1, ml.g4dn.xlarge |
| Quota | 1 instance; capacity not guaranteed |
| Maximum runtime | 1,800 seconds, set in the job and enforced by IAM |
| Maximum compute cost per job | $0.55 (corrected in Phase 2A: the runtime limit excludes download time) |
| Plan reviewed before apply | 11 to add, 0 to change, 0 to destroy |
| IAM policies checked | Access Analyzer and simulator |
| Local tests, secret scan, privacy scan | Pass |
| Cleanup procedure | [Runbook, section 4](../docs/runbook.md) |

## Commands for the next job

```bash
export AWS_PROFILE=<profile listed in operator_principal_arns>
source scripts/env.sh
PY=.venv-train/bin/python
$PY scripts/sm.py prepare
$PY scripts/sm.py upload --bucket $BUCKET --yes
$PY scripts/sm.py submit --run-id <new-id> --bucket $BUCKET --role-arn $ROLE_ARN --approve-usd 0.56
$PY scripts/sm.py wait    grpo-sm-recover-<new-id>-a1
$PY scripts/sm.py collect grpo-sm-recover-<new-id>-a1
```

Use a new run ID each time. Reusing one resumes from its checkpoints.

## Open items

- Set `budget_email` in `terraform/terraform.tfvars` and apply. Until then the budget sends no alerts.
- Phase 2A needs its own approval, including for fault injection.
