"""Models installed for local, on-demand inference."""

import os
from pathlib import Path

APP_ROOT = Path(os.getenv(
    "LOCAL_LLM_APP_ROOT", str(Path.home() / "Library/Application Support/local-llm")
)).expanduser()
MODEL_ROOT = Path(os.getenv("LOCAL_LLM_MODEL_ROOT", str(APP_ROOT / "models"))).expanduser()
RUNTIME_ROOT = APP_ROOT / "runtime/on-demand"
LARM_BUNDLE = MODEL_ROOT / "LARM-ASR-TTS-20261220"
VLM_PATH = MODEL_ROOT / "vlm/Qwen3-VL-4B-Instruct-4bit"
MODEL_IDS = {
    "asr": "qwen3-asr-1.7b",
    "tts": "miyabi-tts",
    "vlm": "qwen3-vl-4b-instruct-4bit",
}
DEFAULT_PORT = 44600
