#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_root}"
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
uv venv --python 3.12 --allow-existing .venv-decisions
uv pip install --python .venv-decisions/bin/python -r decisions/requirements.lock
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 .venv-decisions/bin/python scripts/download_decision_models.py
.venv-decisions/bin/python scripts/build_decision_launchers.py
mkdir -p .debug
.venv-decisions/bin/python - <<'PY'
from pathlib import Path
from dotenv import dotenv_values, set_key
import os
import time
root = Path.cwd()
env_file = root / '.env'
if env_file.exists():
    backup = root / f'.debug/decisions-env-before-{time.time_ns()}.backup'
    backup.write_bytes(env_file.read_bytes())
    backup.chmod(0o600)
else:
    env_file.touch(mode=0o600)
values = dotenv_values(env_file)
set_key(str(env_file), 'LOCAL_LLM_DECISIONS_ENABLED', 'true')
port = values.get('DECISIONS_API_PORT') or '44530'
defaults = {'DECISIONS_API_HOST': '127.0.0.1', 'DECISIONS_API_PORT': port,
            'NEEDLE_API_PORT': '44531', 'LOCAL_LLM_LAYA_BASE_URL': f'http://127.0.0.1:{port}',
            'LOCAL_LLM_NEEDLE_BASE_URL': f"http://127.0.0.1:{values.get('NEEDLE_API_PORT') or '44531'}",
            'LOCAL_LLM_DECISIONS_BASE_URL': f'http://127.0.0.1:{port}', 'LAYA_DEVICE': 'mps'}
for key, value in defaults.items():
    if not values.get(key):
        set_key(str(env_file), key, value)
for name in ['laya', 'needle']:
    target = Path.home() / f'Library/LaunchAgents/com.localLlm.{name}.plist'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text((root / f'launchd/com.localLlm.{name}.plist').read_text().replace('{{LOCAL_LLM_ROOT}}', str(root)))
    print(f'Installed {target}')
PY
# Migrate the earlier combined process to the two named model processes.
if [[ -f "${HOME}/Library/LaunchAgents/com.localLlm.decisions.plist" ]]; then
  launchctl disable "gui/$(id -u)/com.localLlm.decisions"
  launchctl bootout "gui/$(id -u)/com.localLlm.decisions" >/dev/null 2>&1 || true
  mv "${HOME}/Library/LaunchAgents/com.localLlm.decisions.plist" .debug/combined-decisions.plist.backup
fi
./scripts/launchd_autostart enable decisions
# Reload the gateway's provider settings without enabling generic local inference.
if launchctl print "gui/$(id -u)/com.localLlm.llm" >/dev/null 2>&1; then
  launchctl kickstart -k "gui/$(id -u)/com.localLlm.llm"
fi
