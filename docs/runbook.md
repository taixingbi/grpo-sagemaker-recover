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

```bash
export AWS_PROFILE=<profile listed in operator_principal_arns>
source scripts/env.sh
PY=.venv-train/bin/python
$PY scripts/sm.py upload --bucket $BUCKET --yes
$PY scripts/sm.py plan   --run-id <id> --bucket $BUCKET --role-arn $ROLE_ARN
$PY scripts/sm.py submit --run-id <id> --bucket $BUCKET --role-arn $ROLE_ARN --approve-usd 0.37   # PAID
$PY scripts/sm.py wait    grpo-sm-recover-<id>-a1
$PY scripts/sm.py collect grpo-sm-recover-<id>-a1
$PY scripts/sm.py verify-model grpo-sm-recover-<id>-a1
```

`submit` refuses unless `--approve-usd` covers the maximum compute cost of the job.

**Resume:** submit again with the same `--run-id` and `--attempt 2`.
**Stop:** `$PY scripts/sm.py stop <job>`. Billing continues until the job reaches `Stopped`.

## 4. Clean up

```bash
$PY scripts/sm.py cleanup --bucket $BUCKET --prefix runs/<id>         # lists what would go
$PY scripts/sm.py cleanup --bucket $BUCKET --prefix runs/<id> --yes   # deletes all versions; cannot be undone
```

To remove everything, clean up every `runs/` and `inputs/` prefix, then run `terraform -chdir=terraform destroy` as administrator. Destroy fails while the bucket holds data, on purpose.

**Left behind after destroy:** the log group `/aws/sagemaker/TrainingJobs`, which other projects may share, and the job records, which are free. To delete only our log streams, use `aws logs delete-log-stream` as administrator.
