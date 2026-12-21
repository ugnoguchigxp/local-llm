from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from threading import RLock
from typing import Any

from core.decision_provider import LAYA_MODEL_ID, NEEDLE_MODEL_ID

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOLS = json.loads((Path(__file__).parent / "stickman-tools.json").read_text())
WARM_QUESTIONS = {
    "action": {
        "type": "choice",
        "instructions": "指示に合った棒人間の動作を選んでください。",
        "criteria": {
            "left": "左に移動する",
            "right": "右に移動する",
            "jump": "ジャンプする",
            "stop": "停止する",
        },
    }
}


class DecisionRuntime:
    """Keep both checkpoints resident; serialize MPS and Needle's global engine."""

    def __init__(self, model: str | None = None):
        self.models = (model,) if model else (LAYA_MODEL_ID, NEEDLE_MODEL_ID)
        if any(model not in (LAYA_MODEL_ID, NEEDLE_MODEL_ID) for model in self.models):
            raise ValueError("Unknown decision model")
        self.lock = RLock()
        self.laya = None
        self.needle = None
        self.needle_key = None
        self.ready = False
        self.warmup_ms: dict[str, float] = {}
        self.requests = {LAYA_MODEL_ID: 0, NEEDLE_MODEL_ID: 0}

    def warmup(self):
        # Native inference is local. Model acquisition happens only in the download script.
        os.environ["NEEDLE_TELEMETRY"] = "0"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        if LAYA_MODEL_ID in self.models:
            self._warm_laya()
        if NEEDLE_MODEL_ID in self.models:
            self._warm_needle()
        self.ready = True

    def _warm_laya(self):
        import laya
        import torch

        laya_dir = Path(
            os.getenv("LAYA_MODEL_DIR") or ROOT / "models/decisions/laya/multilingual"
        )
        torch.set_num_threads(4)
        started = time.perf_counter()
        self.laya = laya.load(str(laya_dir), device=os.getenv("LAYA_DEVICE", "mps"))
        self.laya.predict("右に移動して", WARM_QUESTIONS)
        self.warmup_ms[LAYA_MODEL_ID] = round((time.perf_counter() - started) * 1000, 2)

    def _warm_needle(self):
        needle_dir = Path(
            os.getenv("NEEDLE_MODEL_DIR") or ROOT / "models/decisions/needle3"
        )
        os.environ["NEEDLE3_LIB_PATH"] = str(needle_dir / "engine/libneedle.dylib")
        # Use the pinned archive as the SDK's base; passing weights= starts a separate worker per toolset.
        from needle.agent import fetch

        archive = needle_dir / "needle3.cact"
        library = needle_dir / "engine/libneedle.dylib"
        if not archive.is_file() or not library.is_file():
            raise FileNotFoundError(
                "Run scripts/download_decision_models.py before starting the decision API"
            )
        cached_archive = Path(fetch.cache_dir(3)) / "needle3.cact"
        if (
            not cached_archive.is_file()
            or hashlib.sha256(cached_archive.read_bytes()).digest()
            != hashlib.sha256(archive.read_bytes()).digest()
        ):
            raise RuntimeError(
                "Needle SDK cache does not match the pinned model; run scripts/download_decision_models.py"
            )
        started = time.perf_counter()
        self._needle_agent(DEFAULT_TOOLS, "").complete("Move right", max_new_tokens=256)
        self.warmup_ms[NEEDLE_MODEL_ID] = round(
            (time.perf_counter() - started) * 1000, 2
        )

    def _needle_agent(self, tools: list[dict[str, Any]], system: str):
        import needle

        key = json.dumps([tools, system], sort_keys=True, ensure_ascii=False)
        if key != self.needle_key:
            if self.needle is not None:
                self.needle.close()
            self.needle = needle.Needle(
                tools=tools,
                system=system,
                auto_date=False,
                stateless=True,
                generation=3,
            )
            self.needle_key = key
        return self.needle

    def predict(
        self, state: Any, questions: dict[str, Any], max_len: int = 1024
    ) -> dict[str, Any]:
        with self.lock:
            self._require_ready()
            if LAYA_MODEL_ID not in self.models:
                raise ValueError("This process does not serve Laya")
            started = time.perf_counter()
            result = self.laya.predict(state, questions, max_len=max_len)
            self.requests[LAYA_MODEL_ID] += 1
            return {
                **result,
                "model": LAYA_MODEL_ID,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }

    def complete(
        self,
        text: str,
        tools: list[dict[str, Any]],
        system: str = "",
        max_new_tokens: int = 256,
    ) -> dict[str, Any]:
        with self.lock:
            self._require_ready()
            if NEEDLE_MODEL_ID not in self.models:
                raise ValueError("This process does not serve Needle")
            started = time.perf_counter()
            result = self._needle_agent(tools, system).complete(
                text, max_new_tokens=max_new_tokens
            )
            self.requests[NEEDLE_MODEL_ID] += 1
            # complete() selects calls only; the simulator remains responsible for execution.
            return {
                **result,
                "model": NEEDLE_MODEL_ID,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }

    def _require_ready(self):
        if not self.ready:
            raise RuntimeError("decision_models_not_ready")

    def health(self) -> dict[str, Any]:
        health = {
            "service": "local-llm-decisions",
            "status": "ready" if self.ready else "loading",
            "warm": self.ready,
            "pid": os.getpid(),
            "process_name": os.getenv("DECISIONS_PROCESS_NAME", "decisions"),
            "models": {
                LAYA_MODEL_ID: {
                    "loaded": self.laya is not None,
                    "device": str(getattr(self.laya, "device", "unknown")),
                    "warmup_ms": self.warmup_ms.get(LAYA_MODEL_ID),
                    "requests": self.requests[LAYA_MODEL_ID],
                },
                NEEDLE_MODEL_ID: {
                    "loaded": self.needle is not None,
                    "device": "cpu",
                    "engine": "3.0.2",
                    "warmup_ms": self.warmup_ms.get(NEEDLE_MODEL_ID),
                    "requests": self.requests[NEEDLE_MODEL_ID],
                },
            },
        }
        health["models"] = {
            key: value for key, value in health["models"].items() if key in self.models
        }
        return health

    def close(self):
        with self.lock:
            self.ready = False
            if self.needle is not None:
                self.needle.close()
            self.needle = None
            self.laya = None
