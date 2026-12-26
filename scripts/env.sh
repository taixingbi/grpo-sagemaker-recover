# Source this: assumes the operator role and exports BUCKET and ROLE_ARN from Terraform outputs.
# Usage: AWS_PROFILE=<profile named in operator_principal_arns> source scripts/env.sh
BUCKET=$(terraform -chdir=terraform output -raw bucket)
ROLE_ARN=$(terraform -chdir=terraform output -raw execution_role_arn)
_creds=$(aws sts assume-role --role-arn "$(terraform -chdir=terraform output -raw operator_role_arn)" --role-session-name sm-operator \
  --duration-seconds 14400 --query 'Credentials.[AccessKeyId,SecretAccessKey,SessionToken]' --output text)
AWS_ACCESS_KEY_ID=$(echo "$_creds" | cut -f1)
AWS_SECRET_ACCESS_KEY=$(echo "$_creds" | cut -f2)
AWS_SESSION_TOKEN=$(echo "$_creds" | cut -f3)
unset AWS_PROFILE _creds
export BUCKET ROLE_ARN AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_PAGER=""
