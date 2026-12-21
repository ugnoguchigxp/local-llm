"""Load the LARM Qwen3-ASR weights and both Japanese adapters in MLX."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
from mlx_qwen3_asr import Session

from local_models import LARM_BUNDLE, MODEL_ROOT, RUNTIME_ROOT
from speech.asr.app import create_app
from speech.asr.backend import MLXASRBackend
from speech.common.settings import asr_settings

ADAPTERS = ("ja-t3-160", "ja-sf-r1-80")


def _adapter_weights(path: Path, expected: str) -> dict[str, mx.array]:
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"Invalid ASR adapter checksum for {path.name}")
    return mx.load(str(path))


def _merge_adapters(session: Session, directory: Path) -> None:
    provenance = json.loads((LARM_BUNDLE / "PROVENANCE.json").read_text())["asr"]
    sf = provenance["sf_adapter"]
    if (provenance["base_adapter"], sf["id"]) != ADAPTERS:
        raise ValueError("Unexpected LARM ASR adapter selection")
    t3_weights = _adapter_weights(directory / f"{ADAPTERS[0]}.safetensors", sf["base_sha256"])
    sf_weights = _adapter_weights(directory / f"{ADAPTERS[1]}.safetensors", sf["sha256"])
    # T3's emit/hold head is a separate training output. Only its projections
    # belong to the model, as in the bundled Provider's merge order.
    t3_weights.pop("gate.weight")
    t3_weights.pop("gate.bias")
    updates = []
    for index, layer in enumerate(session.model.model.layers[-4:]):
        for name in ("q_proj", "v_proj"):
            projection = getattr(layer.self_attn, name)
            original = projection.weight
            value = original
            for weights in (t3_weights, sf_weights):
                left = weights.pop(f"{index}.{name}.a")
                right = weights.pop(f"{index}.{name}.b")
                if (original.dtype != mx.float32 or left.dtype != mx.float32
                        or right.dtype != mx.float32 or left.shape != (8, original.shape[1])
                        or right.shape != (original.shape[0], 8)):
                    raise ValueError(f"Unexpected ASR projection {index}.{name}")
                merged = mx.addmm(value, right, left, alpha=2.0)
                if not mx.all(mx.isfinite(merged)).item() or mx.array_equal(value, merged).item():
                    raise ValueError(f"Invalid ASR adapter update for {index}.{name}")
                value = merged
            updates.append((projection, value))
    if len(updates) != 8 or t3_weights or sf_weights:
        raise ValueError("Incomplete LARM ASR adapter mapping")
    for projection, value in updates:
        projection.weight = value


class LarmASRBackend(MLXASRBackend):
    def load(self) -> None:
        if self.ready:
            return
        session = Session(model=str(self.model_path), dtype=mx.float32)
        # The MLX loader keeps the checkpoint dtype when float32 is requested.
        # LARM merges into an FP32 model even when the base checkpoint is BF16.
        session.model.set_dtype(mx.float32)
        mx.eval(session.model.parameters())
        _merge_adapters(session, self.model_path.parent)
        self._session = session
        self.ready = True

    def model_info(self) -> dict[str, object]:
        return {**super().model_info(), "adapters": list(ADAPTERS) if self.ready else []}


def create_asr_app():
    settings = replace(asr_settings(), data_root=RUNTIME_ROOT / "asr", fake_backend=False, preload=True)
    backend = LarmASRBackend(settings)
    backend.model_path = LARM_BUNDLE / "ASR/model/Qwen3-ASR-1.7B"
    backend.aligner_path = MODEL_ROOT / "aligner/Qwen3-ForcedAligner-0.6B"
    for path in (backend.model_path, backend.aligner_path):
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"ASR asset is missing at {path}")
    return create_app(settings=settings, backend=backend)
