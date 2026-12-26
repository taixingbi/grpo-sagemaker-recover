#!/usr/bin/env bash
# Reproduce Phase 0: download, analyse (in parallel), test. CPU only.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
"$PY" scripts/download_data.py
"$PY" scripts/analyze_bytedance.py & a=$!
"$PY" scripts/analyze_stepfun.py & b=$!
wait "$a"; wait "$b"
"$PY" -m pytest -q tests/test_phase0.py
