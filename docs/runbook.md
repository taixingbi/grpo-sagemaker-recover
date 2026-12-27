# Runbook

Run everything from the repository root. **PAID** marks commands that cost money.

## 1. Install

Needs Python 3.12, Terraform 1.10 or newer, AWS CLI v2, and optionally [gitleaks](https://github.com/gitleaks/gitleaks). About 3 GB of disk.

```bash
python3.12 -m venv .venv       && .venv/bin/pip install -r requirements.txt              # Phase 0
python3.12 -m venv .venv-train && .venv-train/bin/pip install -r requirements-train.txt  # Phase 1
.venv/bin/python scripts/download_data.py
.venv-train/bin/python scripts/sm.py prepare   # downloads and verifies the model and dataset
scripts/check.sh                               # all local checks, about 20 seconds
```

The two environments are separate because Phase 1 must match the package versions in the AWS image.

## 2. Deploy (administrator)

```bash
cp terraform/terraform.tfvars.example terraform/terraform.tfvars   # then edit
export AWS_PROFILE=<administrator-profile>
terraform -chdir=terraform init
terraform -chdir=terraform plan -out=phase1.tfplan    # review
terraform -chdir=terraform apply phase1.tfplan
```

## 3. Run a job (operator)

**Blocked at present.** While `configs/aws_hold.txt` exists, sign-in refuses. Only the account owner removes it, after access is restored.

```bash
export AWS_PROFILE=<profile listed in operator_principal_arns>
source scripts/env.sh || echo "sign-in failed: stop here"
PY=.venv-train/bin/python
$PY scripts/sm.py upload --bucket $BUCKET --yes
$PY scripts/sm.py plan   --run-id <id> --bucket $BUCKET --role-arn $ROLE_ARN
$PY scripts/sm.py submit --run-id <id> --bucket $BUCKET --role-arn $ROLE_ARN --approve-usd 0.56   # PAID
$PY scripts/sm.py wait    grpo-sm-recover-<id>-a1
$PY scripts/sm.py collect grpo-sm-recover-<id>-a1
$PY scripts/sm.py verify-model grpo-sm-recover-<id>-a1
```

`submit` refuses unless `--approve-usd` covers the maximum compute cost of the job.

**Resume:** submit again with the same `--run-id` and `--attempt 2`.
**Stop:** `$PY scripts/sm.py stop <job>`. Billing continues until the job reaches `Stopped`.

## 4. Reproduce Phase 2B (local, free)

```bash
$PY scripts/local_faults.py            # cause 25 local cases with a tiny model, under a minute
$PY scripts/local_faults.py --curves   # real 135M model on CPU, slower
$PY scripts/validate_env.py            # compare the simulator with the Phase 2A episodes
$PY scripts/phase2b_benchmark.py       # score all rules on the public scenarios, rebuild the dataset
$PY scripts/phase2b_v2_benchmark.py    # second round: version 2 of the simulator, revised rules
$PY scripts/phase2b_v2_rewording.py    # the same failures in other words
$PY scripts/phase2b_cloud.py plan      # cloud pilot: jobs and worst-case cost, launches nothing
```

`recovery_env/freeze.json` holds the hashes of everything that must not change. The private scenarios are not in the repository, so `--heldout` works only for the project owner. Published totals are in `analysis/phase2b_heldout_totals.json`. Version 2 has its own `freeze_v2.json` and `phase2b_v2_heldout_totals.json`.

## 5. Reproduce Phase 2C (local)

```bash
$PY scripts/phase2c_validate.py        # every public scenario is solvable and leaks nothing, seconds
$PY scripts/phase2c_benchmark.py --dev # all rules, and the stored agent runs, seconds
$PY scripts/phase2c_local_errors.py    # cause the new error texts on CPU, under a minute
$PY scripts/phase2c_local_runs.py      # real training script against the simulator, under a minute
AGENT_CLAUDE=<claude program> $PY scripts/phase2c_agent.py --dev --out /tmp/agent.json   # LLM agent, about 2 minutes; uses your Claude plan
```

The agent run needs a signed-in Claude Code CLI (2.1.358 was used). It stops near the plan's usage limit. Without `--out` it keeps and skips the stored runs. Hashes are in `recovery_env/freeze_2c.json`, private totals in `analysis/phase2c_heldout_totals.json`. `--heldout` works only for the project owner.

## 6. Clean up

```bash
$PY scripts/sm.py cleanup --bucket $BUCKET --prefix runs/<id>         # lists what would go
$PY scripts/sm.py cleanup --bucket $BUCKET --prefix runs/<id> --yes   # deletes all versions; cannot be undone
```

To remove everything, clean up every `runs/` and `inputs/` prefix, then run `terraform -chdir=terraform destroy` as administrator. Destroy fails while the bucket holds data, on purpose.

**Left behind after destroy:** the log group `/aws/sagemaker/TrainingJobs`, which other projects may share, and the job records, which are free. To delete only our log streams, use `aws logs delete-log-stream` as administrator.
