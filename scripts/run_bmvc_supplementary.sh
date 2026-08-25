#!/usr/bin/env bash
# Unified BMVC 2026 supplementary experiment launcher.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if command -v python >/dev/null 2>&1; then
        PYTHON_BIN=python
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN=python3
    else
        echo "Python was not found; set PYTHON_BIN to the project interpreter." >&2
        exit 127
    fi
fi

cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" tools/audit_capacity_match.py
exec "${PYTHON_BIN}" tools/run_bmvc_supplementary.py "$@"
