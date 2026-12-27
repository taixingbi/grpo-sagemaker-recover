# Source this for long runs: a profile that renews the operator role by itself (scripts/env.sh lasts 4 hours).
# Usage: source scripts/operator_profile.sh <source-profile> || exit 1
# Fails closed in the same way as scripts/env.sh.
_operator_profile() {
  local source="${1:-}" role
  unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_DEFAULT_PROFILE SM_OPERATOR_SESSION
  export AWS_PROFILE=operator-role-not-assumed AWS_EC2_METADATA_DISABLED=true
  [ ! -e configs/aws_hold.txt ] || { echo "operator_profile.sh: AWS is on hold, see configs/aws_hold.txt" >&2; return 1; }
  case "$source" in
    "") echo "operator_profile.sh: name the source profile" >&2; return 1 ;;
    default|root|admin) echo "operator_profile.sh: profile $source must not be used in this project" >&2; return 1 ;;
  esac
  BUCKET=$(AWS_PROFILE=$source terraform -chdir=terraform output -raw bucket) && ROLE_ARN=$(AWS_PROFILE=$source terraform -chdir=terraform output -raw execution_role_arn) \
    && role=$(AWS_PROFILE=$source terraform -chdir=terraform output -raw operator_role_arn) && [ -n "$role" ] || { echo "operator_profile.sh: no Terraform outputs; nothing exported" >&2; return 1; }
  mkdir -p experiments/phase2a || return 1
  cat > experiments/phase2a/aws_config <<EOF || return 1
[profile sm-operator]
role_arn = $role
source_profile = $source
duration_seconds = 14400
region = us-east-1
[profile $source]
region = us-east-1
EOF
  export BUCKET ROLE_ARN AWS_CONFIG_FILE=$PWD/experiments/phase2a/aws_config AWS_PROFILE=sm-operator AWS_PAGER=""
}
_operator_profile "${1:-}"
