#!/usr/bin/env python3
"""Acquire pinned checkpoints; no downloads occur during API startup."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "models/manifests/decisions.json").read_text())
    targets = {
        "laya": Path(
            os.getenv("LAYA_MODEL_DIR") or ROOT / "models/decisions/laya/multilingual"
        ).parent,
        "needle3": Path(
            os.getenv("NEEDLE_MODEL_DIR") or ROOT / "models/decisions/needle3"
        ),
    }
    for name, model in manifest.items():
        snapshot_download(
            model["repo"],
            revision=model["revision"],
            allow_patterns=model["allow_patterns"],
            local_dir=targets[name],
        )
        print(f"Downloaded {model['model_id']}: {targets[name]}", flush=True)
    needle_model = manifest["needle3"]
    needle_dir = targets["needle3"]
    engine_dir = needle_dir / "engine"
    engine_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(needle_dir / needle_model["engine_wheel"]) as archive:
        (engine_dir / "libneedle.dylib").write_bytes(
            archive.read("needle/libneedle3.dylib")
        )
    from needle.agent.fetch import cache_dir

    sdk_cache = Path(cache_dir(3))
    sdk_cache.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(needle_dir / "needle3.cact", sdk_cache / "needle3.cact")
    artifacts = [
        targets["laya"] / "multilingual/model.safetensors",
        needle_dir / "needle3.cact",
        engine_dir / "libneedle.dylib",
    ]
    checksums = {
        str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in artifacts
    }
    (ROOT / "models/decisions").mkdir(parents=True, exist_ok=True)
    (ROOT / "models/decisions/downloaded.json").write_text(
        json.dumps(checksums, indent=2) + "\n"
    )
    print(json.dumps(checksums, indent=2))


if __name__ == "__main__":
    main()
