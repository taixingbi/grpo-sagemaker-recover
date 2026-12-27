# Source this: assumes the operator role and exports BUCKET and ROLE_ARN from Terraform outputs.
# Usage: AWS_PROFILE=<profile named in operator_principal_arns> source scripts/env.sh || exit 1
# On any failure it returns 1, exports no keys and points AWS_PROFILE at a profile that does not exist, so that no
# later AWS command can use another identity. That happened once: reports/incident_2026-12-26_aws_access.md
_operator_env() {
  local source="${AWS_PROFILE:-}" creds id secret token role
  unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_DEFAULT_PROFILE SM_OPERATOR_SESSION
  export AWS_PROFILE=operator-role-not-assumed AWS_EC2_METADATA_DISABLED=true
  [ ! -e configs/aws_hold.txt ] || { echo "env.sh: AWS is on hold, see configs/aws_hold.txt" >&2; return 1; }
  case "$source" in
    ""|operator-role-not-assumed) echo "env.sh: set AWS_PROFILE first" >&2; return 1 ;;
    default|root|admin) echo "env.sh: profile $source must not be used in this project" >&2; return 1 ;;
  esac
  BUCKET=$(AWS_PROFILE=$source terraform -chdir=terraform output -raw bucket) && ROLE_ARN=$(AWS_PROFILE=$source terraform -chdir=terraform output -raw execution_role_arn) \
    && role=$(AWS_PROFILE=$source terraform -chdir=terraform output -raw operator_role_arn) && [ -n "$role" ] || { echo "env.sh: no Terraform outputs; nothing exported" >&2; return 1; }
  creds=$(AWS_PROFILE=$source aws sts assume-role --role-arn "$role" --role-session-name sm-operator \
    --duration-seconds 14400 --query 'Credentials.[AccessKeyId,SecretAccessKey,SessionToken]' --output text) || { echo "env.sh: could not assume the operator role; nothing exported" >&2; return 1; }
  id=$(echo "$creds" | cut -f1) secret=$(echo "$creds" | cut -f2) token=$(echo "$creds" | cut -f3)
  [ -n "$id" ] && [ -n "$secret" ] && [ -n "$token" ] && [ "$id" != None ] || { echo "env.sh: incomplete credentials; nothing exported" >&2; return 1; }
  export BUCKET ROLE_ARN AWS_ACCESS_KEY_ID="$id" AWS_SECRET_ACCESS_KEY="$secret" AWS_SESSION_TOKEN="$token" AWS_PAGER="" SM_OPERATOR_SESSION="$id"
  unset AWS_PROFILE
}
_operator_env
