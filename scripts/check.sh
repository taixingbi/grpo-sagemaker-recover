#!/usr/bin/env bash
# All local checks: CPU only, no AWS account needed. Independent parts run in parallel.
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
declare -a names pids
logs=$(mktemp -d); trap 'rm -rf "$logs"' EXIT
start() { names+=("$1"); shift; "$@" >"$logs/${#names[@]}" 2>&1 & pids+=($!); }
start "phase 0 tests"  .venv/bin/python -m pytest -q tests/test_phase0.py
start "ops tests"      .venv-train/bin/python -m pytest -q tests/test_ops.py
start "credential tests" .venv-train/bin/python -m pytest -q tests/test_credentials.py
start "phase 2a tests" .venv-train/bin/python -m pytest -q tests/test_phase2a.py
start "phase 2b tests" .venv-train/bin/python -m pytest -q tests/test_phase2b.py
start "phase 2b v2 tests" .venv-train/bin/python -m pytest -q tests/test_phase2b_v2.py
start "phase 2c tests" .venv-train/bin/python -m pytest -q tests/test_phase2c.py
start "phase 3 tests"  .venv/bin/python -m pytest -q tests/test_phase3.py
start "training tests" .venv-train/bin/python -m pytest -q tests/test_training_local.py -k "not pilot_faults"
start "pilot fault test" .venv-train/bin/python -m pytest -q tests/test_training_local.py -k pilot_faults
start "terraform"      bash -c 'terraform fmt -check -recursive terraform && terraform -chdir=terraform init -backend=false -input=false >/dev/null && terraform -chdir=terraform validate -no-color'
command -v gitleaks >/dev/null && start "secret scan" gitleaks dir --no-banner --redact --config .gitleaks.toml .
start "privacy scan"   bash -c '! git grep -nIE --untracked "/Users/[a-z]|[0-9]{12}\.dkr\.ecr|arn:aws:[a-z0-9-]*:[a-z0-9-]*:[0-9]{12}:|@gmail\.com" -- . | grep -vE "763104351884|123456789012"'
code=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then s=ok; else s=FAILED; code=1; fi
  printf '%-18s %-7s %s\n' "${names[$i]}" "$s" "$(tail -1 "$logs/$((i + 1))")"
  [ "$s" = ok ] || tail -40 "$logs/$((i + 1))"
done
exit $code
