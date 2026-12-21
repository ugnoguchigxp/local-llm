from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx

from shared.auth import access_token, is_truthy, require_auth

LAYA_MODEL_ID = "laya-multilingual"
NEEDLE_MODEL_ID = "needle-v3"
DECISION_MODELS = (LAYA_MODEL_ID, NEEDLE_MODEL_ID)


def decisions_enabled() -> bool:
    return is_truthy(os.getenv("LOCAL_LLM_DECISIONS_ENABLED"), default=False)


def is_decision_model(model: str | None) -> bool:
    return model in DECISION_MODELS


def decision_base_url() -> str:
    return os.getenv("LOCAL_LLM_DECISIONS_BASE_URL", "http://127.0.0.1:44530").rstrip(
        "/"
    )


def public_decision_models() -> list[dict[str, Any]]:
    if not decisions_enabled():
        return []
    return [
        {"id": model, "object": "model", "created": 0, "owned_by": owner}
        for model, owner in [
            (LAYA_MODEL_ID, "convaiinnovations"),
            (NEEDLE_MODEL_ID, "cactus-compute"),
        ]
    ]


def model_base_url(model: str) -> str:
    if model == LAYA_MODEL_ID:
        return os.getenv("LOCAL_LLM_LAYA_BASE_URL", decision_base_url()).rstrip("/")
    return os.getenv("LOCAL_LLM_NEEDLE_BASE_URL", "http://127.0.0.1:44531").rstrip("/")


def decision_status() -> dict[str, Any]:
    return {
        "status": "configured" if decisions_enabled() else "disabled",
        "baseUrl": decision_base_url(),
        "baseUrls": {model: model_base_url(model) for model in DECISION_MODELS},
        "models": list(DECISION_MODELS) if decisions_enabled() else [],
        "healthEndpoint": "/v1/decisions/status",
        "endpoints": {
            LAYA_MODEL_ID: "/v1/systemone",
            NEEDLE_MODEL_ID: "/v1/needle/completions",
        },
    }


class DecisionProvider:
    def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None):
        self.transport = transport

    async def request(
        self, method: str, endpoint: str, payload: dict[str, Any] | None = None
    ) -> httpx.Response:
        if not decisions_enabled():
            raise RuntimeError("decisions_disabled")
        headers = {}
        if require_auth():
            headers["Authorization"] = f"Bearer {access_token()}"
        async with httpx.AsyncClient(timeout=60.0, transport=self.transport) as client:
            if method == "GET" and endpoint == "health":

                async def health(model):
                    try:
                        response = await client.get(
                            f"{model_base_url(model)}/health",
                            headers=headers,
                            timeout=5,
                        )
                        response.raise_for_status()
                        return response.json()
                    except httpx.HTTPError:
                        return {"warm": False, "status": "unavailable"}

                states = await asyncio.gather(
                    *(health(model) for model in DECISION_MODELS)
                )
                warm = all(state.get("warm") for state in states)
                models = {
                    model: {
                        **state.get("models", {}).get(model, {"loaded": False}),
                        "process_name": state.get("process_name"),
                        "pid": state.get("pid"),
                        "status": state.get(
                            "status", "ready" if state.get("warm") else "unavailable"
                        ),
                    }
                    for model, state in zip(DECISION_MODELS, states)
                }
                return httpx.Response(
                    200 if warm else 503,
                    json={
                        "service": "local-llm-decisions",
                        "warm": warm,
                        "status": "ready" if warm else "unavailable",
                        "models": models,
                    },
                )
            model = LAYA_MODEL_ID if endpoint == "v1/systemone" else NEEDLE_MODEL_ID
            if endpoint == "v1/chat/completions":
                model = (payload or {}).get("model", "")
                if model not in DECISION_MODELS:
                    raise ValueError("Unknown decision model")
            return await client.request(
                method,
                f"{model_base_url(model)}/{endpoint.lstrip('/')}",
                json=payload,
                headers=headers,
            )
