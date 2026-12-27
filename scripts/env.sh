# Source this: assumes the operator role and exports BUCKET and ROLE_ARN from Terraform outputs.
# Usage: AWS_PROFILE=<profile named in operator_principal_arns> source scripts/env.sh || exit 1
# On any failure it returns 1 and leaves AWS_PROFILE set. Empty keys without a profile would make AWS tools use the
# `default` profile, which happened once: reports/incident_2026-12-26_aws_access.md
_operator_env() {
  local creds id secret token
  [ -n "${AWS_PROFILE:-}" ] || { echo "env.sh: set AWS_PROFILE first" >&2; return 1; }
  unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
  BUCKET=$(terraform -chdir=terraform output -raw bucket) && ROLE_ARN=$(terraform -chdir=terraform output -raw execution_role_arn) || return 1
  creds=$(aws sts assume-role --role-arn "$(terraform -chdir=terraform output -raw operator_role_arn)" --role-session-name sm-operator \
    --duration-seconds 14400 --query 'Credentials.[AccessKeyId,SecretAccessKey,SessionToken]' --output text) || { echo "env.sh: could not assume the operator role; nothing exported" >&2; return 1; }
  id=$(echo "$creds" | cut -f1) secret=$(echo "$creds" | cut -f2) token=$(echo "$creds" | cut -f3)
  [ -n "$id" ] && [ -n "$secret" ] && [ -n "$token" ] || { echo "env.sh: incomplete credentials; nothing exported" >&2; return 1; }
  export BUCKET ROLE_ARN AWS_ACCESS_KEY_ID="$id" AWS_SECRET_ACCESS_KEY="$secret" AWS_SESSION_TOKEN="$token" AWS_PAGER=""
  unset AWS_PROFILE
}
_operator_env
