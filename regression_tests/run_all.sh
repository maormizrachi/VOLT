#!/usr/bin/env bash
# VOLT's regression tests: forwards every argument to THUNDER with VOLT's configuration
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${ROOT}/regression_tests/THUNDER/run_all.sh" \
  --thunder-config "${ROOT}/regression_tests/config.json" "$@"
