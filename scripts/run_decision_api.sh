#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${project_root}/.env" ]]; then
  set -a
  source "${project_root}/.env"
  set +a
fi
export PYTHONPATH="${project_root}:${PYTHONPATH:-}"
export NEEDLE_TELEMETRY=0
export DO_NOT_TRACK=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd "${project_root}"
process_name="${1:-laya}"
case "${process_name}" in
  laya) export DECISIONS_MODEL=laya-multilingual; port="${DECISIONS_API_PORT:-44530}" ;;
  needle) export DECISIONS_MODEL=needle-v3; port="${NEEDLE_API_PORT:-44531}" ;;
  *) echo "Usage: run_decision_api.sh laya|needle" >&2; exit 2 ;;
esac
export DECISIONS_PROCESS_NAME="${process_name}"
export DECISIONS_PYTHON_EXECUTABLE="${project_root}/.venv-decisions/bin/python"
export DECISIONS_PYTHON_LIBRARY="$(cat "${project_root}/models/decisions/bin/python-library.txt")"
exec "${project_root}/models/decisions/bin/${process_name}" -m uvicorn decisions.api:app \
  --host "${DECISIONS_API_HOST:-127.0.0.1}" --port "${port}" --workers 1
