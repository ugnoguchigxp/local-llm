"""Known local artifacts. Never interpret an API model name as a path."""

import os
from dataclasses import dataclass
from pathlib import Path

from local_models import (
    LARM_BUNDLE,
    MODEL_IDS,
    MODEL_ROOT,
    RUNTIME_ROOT,
    VLM_PATH,
)

PROJECT = Path(__file__).resolve().parents[1]
PYTHON = RUNTIME_ROOT / "venv/bin/python"
TORCH_PYTHON = PROJECT / ".venv-decisions/bin/python"
OCR_PYTHON = RUNTIME_ROOT / "ocr-venv/bin/python"
RURI = "ruri-v3-310m"
CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
SPEECH = "/v1/audio/speech"
VOICES = "/v1/audio/voices"
TRANSCRIBE = "/v1/audio/transcriptions"
EMBEDDINGS = "/v1/embeddings"
OCR = "/v1/ocr"
OCR_ROOT = Path.home() / ".paddlex/official_models"
OCR_MODELS = {"pp-ocrv6-medium": "PP-OCRv6_medium"}


@dataclass(frozen=True)
class Model:
    endpoints: tuple[str, ...]
    executable: Path
    files: tuple[Path, ...]
    group: str = ""

    def installed(self) -> bool:
        return (
            self.executable.is_file()
            and os.access(self.executable, os.X_OK)
            and all(path.is_file() for path in self.files)
        )


def encoder_path(name: str) -> Path:
    local = MODEL_ROOT / "embedding" / name
    if local.is_dir():
        return local
    hub = Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    repo = hub / f"models--cl-nagoya--{name}"
    try:
        revision = (repo / "refs/main").read_text().strip()
    except OSError:
        # A download pinned to a revision may have no refs/main.
        snapshots = list((repo / "snapshots").glob("*/model.safetensors"))
        return snapshots[0].parent if len(snapshots) == 1 else local
    return repo / "snapshots" / revision


RURI_PATH = encoder_path(RURI)
ASR_DIR = LARM_BUNDLE / "ASR/model"
ALIGNER = MODEL_ROOT / "aligner/Qwen3-ForcedAligner-0.6B"
CATALOG = {
    MODEL_IDS["vlm"]: Model((CHAT, RESPONSES), PYTHON, (VLM_PATH / "model.safetensors",), "large"),
    MODEL_IDS["asr"]: Model(
        (TRANSCRIBE,),
        PYTHON,
        (
            ASR_DIR / "Qwen3-ASR-1.7B/model-00001-of-00002.safetensors",
            ASR_DIR / "Qwen3-ASR-1.7B/model-00002-of-00002.safetensors",
            ASR_DIR / "ja-t3-160.safetensors",
            ASR_DIR / "ja-sf-r1-80.safetensors",
            ALIGNER / "model.safetensors",
            LARM_BUNDLE / "PROVENANCE.json",
        ),
        "large",
    ),
    MODEL_IDS["tts"]: Model(
        (SPEECH, VOICES),
        PYTHON,
        (
            LARM_BUNDLE / "TTS/models/miyabi-full-q8_0.gguf",
            LARM_BUNDLE / "TTS/provider/apps/miyabi-tts/miyabi_provider.py",
            RUNTIME_ROOT / "speech-0.20.0/speech",
        ),
    ),
    RURI: Model(
        (EMBEDDINGS,),
        TORCH_PYTHON,
        (RURI_PATH / "config.json", RURI_PATH / "tokenizer.json", RURI_PATH / "model.safetensors"),
    ),
    **{
        name: Model(
            (OCR,),
            OCR_PYTHON,
            tuple(
                OCR_ROOT / f"{prefix}_{part}" / f"inference.{ext}"
                for part in ("det", "rec")
                for ext in ("json", "pdiparams", "yml")
            ),
        )
        for name, prefix in OCR_MODELS.items()
    },
}
