#!/usr/bin/env bash
set -euo pipefail
FRAMEWORK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK_PYTHON="${SECFL_PYTHON:-$FRAMEWORK_ROOT/.venv/bin/python}"

if [[ ! -x "$FRAMEWORK_PYTHON" ]]; then
    printf '找不到框架 Python 环境：%s\n' "$FRAMEWORK_PYTHON" >&2
    exit 1
fi

cd -- "$FRAMEWORK_ROOT"
exec "$FRAMEWORK_PYTHON" "$FRAMEWORK_ROOT/main.py" "$@"
