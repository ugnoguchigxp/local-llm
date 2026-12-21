#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
app_root="${LOCAL_LLM_APP_ROOT:-$HOME/Library/Application Support/local-llm}"
model_root="${LOCAL_LLM_MODEL_ROOT:-$app_root/models}"
runtime_dir="$app_root/runtime/on-demand"
bundle="$model_root/LARM-ASR-TTS-20261220"
aligner_dir="$model_root/aligner/Qwen3-ForcedAligner-0.6B"
aligner_source="${LOCAL_LLM_ALIGNER_SOURCE:-$HOME/Code/knowledge_interview/.ki/hf/hub/models--Qwen--Qwen3-ForcedAligner-0.6B/snapshots/c7cbfc2048c462b0d63a45797104fc9db3ad62b7}"
launcher="$HOME/.local/bin/local-model"

if [[ "$(uname -s):$(uname -m)" != Darwin:arm64 ]]; then
  printf 'This installation requires macOS on Apple Silicon.\n' >&2
  exit 1
fi
for required in "$bundle/PROVENANCE.json" "$model_root/vlm/Qwen3-VL-4B-Instruct-4bit/model.safetensors"; do
  if [[ ! -f "$required" ]]; then
    printf 'Missing model asset %s\n' "$required" >&2
    exit 1
  fi
done
if [[ -e "$launcher" || -L "$launcher" ]]; then
  if [[ ! -L "$launcher" || "$(readlink "$launcher")" != "$project_root/scripts/local-model" ]]; then
    printf 'The CLI installation path is occupied: %s\n' "$launcher" >&2
    exit 1
  fi
fi

mkdir -p "$runtime_dir" "$(dirname "$launcher")"
if [[ ! -x "$runtime_dir/venv/bin/python" ]]; then
  uv venv --python 3.12 "$runtime_dir/venv"
fi
python_bin="$runtime_dir/venv/bin/python"
uv pip install --python "$python_bin" -r "$project_root/local_models/requirements.txt"

if [[ ! -x "$runtime_dir/speech-0.20.0/speech" ]]; then
  staging_dir="$(mktemp -d "$runtime_dir/.speech-download.XXXXXX")"
  trap 'rm -rf "$staging_dir"' EXIT
  archive=speech-0.20.0-macos-arm64-metal.zip
  curl -fsSL --retry 2 -o "$staging_dir/$archive" \
    "https://github.com/nyosegawa/speech.cpp/releases/download/v0.20.0/$archive"
  (
    cd "$staging_dir"
    printf '%s  %s\n' 51a42cc2b0ad5e084de9f82d9d382af9b777bfeb4f7f058c7fcbc1607940be3a "$archive" | shasum -a 256 -c -
    unzip -q "$archive" -d extracted
  )
  "$staging_dir/extracted/speech" --version
  mv "$staging_dir/extracted" "$runtime_dir/speech-0.20.0"
fi

if [[ ! -f "$aligner_dir/config.json" ]]; then
  "$python_bin" - "$aligner_source" "$aligner_dir" <<'PY'
import os
import shutil
import sys
from pathlib import Path
from tempfile import mkdtemp

source, target = map(Path, sys.argv[1:])
if not (source / "config.json").is_file() or not (source / "model.safetensors").is_file():
    raise SystemExit(f"Set LOCAL_LLM_ALIGNER_SOURCE to the installed ForcedAligner snapshot: {source}")
if target.exists() or target.is_symlink():
    raise SystemExit(f"The ForcedAligner destination is occupied: {target}")
target.parent.mkdir(parents=True, exist_ok=True)
staging = Path(mkdtemp(prefix=".forced-aligner-", dir=target.parent))
try:
    for item in source.rglob("*"):
        if item.is_file():
            name = staging / item.relative_to(source)
            name.parent.mkdir(parents=True, exist_ok=True)
            os.link(item.resolve(strict=True), name)
    staging.rename(target)
finally:
    if staging.is_dir():
        shutil.rmtree(staging)
PY
fi

if [[ ! -L "$launcher" ]]; then
  ln -s "$project_root/scripts/local-model" "$launcher"
fi
printf 'Installed %s\n' "$launcher"
