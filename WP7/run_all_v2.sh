#!/usr/bin/env bash
# Portable runner for the original v2.1 sequence; does not alter test definitions.
set -euo pipefail
CODE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_ROOT="${GLACIER_DATA_ROOT:-$CODE_ROOT/data}"
PYTHON_BIN="${GLACIER_PYTHON:-python3}"
export GLACIER_DATA_ROOT="$DATA_ROOT"
mkdir -p "$DATA_ROOT/WP7/results_v2"
for step in "null 99" "main 999" "groups 999" "spatial 999" "noib 999" "sens 199" "boot 200" "loo"; do
  read -r -a args <<< "$step"
  name="${args[0]}"
  "$PYTHON_BIN" -u "$CODE_ROOT/WP7/run_v2.py" "${args[@]}" > "$DATA_ROOT/WP7/results_v2/$name.log" 2>&1
done
