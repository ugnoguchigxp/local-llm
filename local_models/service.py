"""Manage one session-only API on macOS without changing login items."""

import os
import plistlib
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import httpx

from local_models import DEFAULT_PORT, RUNTIME_ROOT
from local_models.catalog import PROJECT
from shared.auth import access_token, require_auth

LABEL = "com.local-llm.model-api"
DOMAIN = f"gui/{os.getuid()}"
ADDRESS = f"http://127.0.0.1:{DEFAULT_PORT}"
LOG = RUNTIME_ROOT / "api.log"


def launchctl(*args: str) -> bool:
    return (
        subprocess.run(
            ["/bin/launchctl", *args],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


def loaded() -> bool:
    return launchctl("print", f"{DOMAIN}/{LABEL}")


def start():
    if loaded():
        if healthy():
            return
        if not launchctl("bootout", f"{DOMAIN}/{LABEL}"):
            raise RuntimeError(f"Could not unload the stopped job {LABEL}")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", DEFAULT_PORT)) == 0:
            raise RuntimeError(f"{ADDRESS} is already in use")
    if require_auth() and not access_token():
        raise ValueError("Set LOCAL_LLM_ACCESS_TOKEN when authentication is enabled")
    env = {
        "HOME": str(Path.home()),
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "LOCAL_LLM_REQUIRE_AUTH": str(require_auth()).lower(),
    }
    if require_auth():
        env["LOCAL_LLM_ACCESS_TOKEN"] = access_token()
    for key in ("LOCAL_LLM_APP_ROOT", "LOCAL_LLM_MODEL_ROOT", "HF_HUB_CACHE"):
        if key in os.environ:
            env[key] = os.environ[key]
    LOG.touch(mode=0o600, exist_ok=True)
    job = {
        "Label": LABEL,
        "ProgramArguments": [str(PROJECT / "scripts/local-model"), "api"],
        "WorkingDirectory": str(PROJECT),
        "EnvironmentVariables": env,
        "RunAtLoad": True,
        "StandardOutPath": str(LOG),
        "StandardErrorPath": str(LOG),
    }
    # Bootstrap from a private temporary directory, outside ~/Library/LaunchAgents.
    with tempfile.TemporaryDirectory(dir=RUNTIME_ROOT) as folder:
        path = Path(folder) / f"{LABEL}.plist"
        path.write_bytes(plistlib.dumps(job))
        if not launchctl("bootstrap", DOMAIN, str(path)):
            raise RuntimeError(f"Could not start {LABEL}")
    for _ in range(100):
        if healthy():
            return
        time.sleep(0.2)
    launchctl("bootout", f"{DOMAIN}/{LABEL}")
    raise RuntimeError(f"Startup failed. Check {LOG}")


def healthy() -> bool:
    try:
        response = httpx.get(f"{ADDRESS}/health", timeout=1, trust_env=False)
        return response.status_code in {200, 401}
    except httpx.HTTPError:
        return False


def manage(command: str):
    if command == "stop":
        if loaded() and not launchctl("bootout", f"{DOMAIN}/{LABEL}"):
            raise RuntimeError(f"Could not stop {LABEL}")
        print("Model API stopped")
        return
    if command == "start":
        start()
    if not loaded():
        print("Model API stopped")
    elif healthy():
        print(f"Model API running at {ADDRESS}/v1")
    else:
        raise RuntimeError(f"Model API unavailable. Check {LOG} or run stop and start.")
