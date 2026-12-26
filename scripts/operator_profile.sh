# Source this for long runs: a profile that renews the operator role by itself (scripts/env.sh lasts 4 hours).
# Usage: source scripts/operator_profile.sh <source-profile>
export BUCKET=$(terraform -chdir=terraform output -raw bucket) ROLE_ARN=$(terraform -chdir=terraform output -raw execution_role_arn)
mkdir -p experiments/phase2a
cat > experiments/phase2a/aws_config <<EOF
[profile sm-operator]
role_arn = $(terraform -chdir=terraform output -raw operator_role_arn)
source_profile = $1
duration_seconds = 14400
region = us-east-1
[profile $1]
region = us-east-1
EOF
export AWS_CONFIG_FILE=$PWD/experiments/phase2a/aws_config AWS_PROFILE=sm-operator AWS_PAGER=""
