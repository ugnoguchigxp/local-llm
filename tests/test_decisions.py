from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from core.decision_provider import DecisionProvider, public_decision_models
from decisions.api import app as decision_app
from decisions.runtime import WARM_QUESTIONS, DecisionRuntime


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_REQUIRE_AUTH", "false")

    class FakeRuntime:
        models = ("laya-multilingual", "needle-v3")

        def predict(self, state, questions, max_len):
            return {
                "answers": {"action": {"choice": "right"}},
                "usage": {"input_tokens": 12, "output_tokens": 0},
            }

        def complete(self, text, tools, system, max_new_tokens):
            return {
                "success": True,
                "function_calls": [
                    {"name": "move", "arguments": {"direction": "right"}}
                ],
            }

        def health(self):
            return {"warm": True}

    monkeypatch.setattr("decisions.api.runtime", FakeRuntime())
    return TestClient(decision_app)


def test_native_and_chat_laya(client):
    response = client.post(
        "/v1/systemone", json={"state": "右へ", "questions": WARM_QUESTIONS}
    )
    assert response.status_code == 200
    assert response.json()["answers"]["action"]["choice"] == "right"
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "laya-multilingual",
            "messages": [{"role": "user", "content": "右へ"}],
            "questions": WARM_QUESTIONS,
        },
    )
    assert response.status_code == 200
    assert (
        json.loads(response.json()["choices"][0]["message"]["content"])["action"][
            "choice"
        ]
        == "right"
    )
    assert response.json()["usage"]["total_tokens"] == 12


def test_needle_chat_returns_calls_without_execution(client):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "needle-v3",
            "messages": [{"role": "user", "content": "Move right"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "move",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "direction": {
                                    "type": "string",
                                    "enum": ["left", "right"],
                                }
                            },
                            "required": ["direction"],
                        },
                    },
                }
            ],
            "tool_choice": "required",
        },
    )
    assert response.status_code == 200
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {
        "direction": "right"
    }


@pytest.mark.parametrize(
    "body,status",
    [
        (
            {
                "model": "laya-multilingual",
                "messages": [{"role": "user", "content": "hi"}],
            },
            400,
        ),
        (
            {
                "model": "laya-multilingual",
                "messages": [{"role": "user", "content": "hi"}],
                "questions": {"a": {}},
                "max_len": 9000,
            },
            422,
        ),
        ({"model": "needle-v3", "messages": [{"role": "user", "content": "hi"}]}, 400),
        (
            {
                "model": "needle-v3",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
            400,
        ),
        (
            {
                "model": "needle-v3",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"function": {"name": "move", "parameters": {}}}],
                "tool_choice": "none",
            },
            400,
        ),
    ],
)
def test_unsupported_chat_is_explicit(client, body, status):
    assert client.post("/v1/chat/completions", json=body).status_code == status


def test_native_validation_and_auth(client, monkeypatch):
    assert (
        client.post(
            "/v1/systemone", json={"state": "hello", "questions": {}}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/v1/needle/completions", json={"input": "right", "tools": [{}]}
        ).status_code
        == 400
    )
    monkeypatch.setenv("LOCAL_LLM_REQUIRE_AUTH", "true")
    monkeypatch.setenv("LOCAL_LLM_ACCESS_TOKEN", "test-secret")
    assert (
        client.post("/v1/needle/completions", json={"input": "right"}).status_code
        == 401
    )
    assert (
        client.post(
            "/v1/needle/completions",
            json={"input": "right"},
            headers={"Authorization": "Bearer test-secret"},
        ).status_code
        == 200
    )


def test_needle_refusal_and_invalid_arguments(client, monkeypatch):
    def response(result):
        monkeypatch.setattr("decisions.api.runtime.complete", lambda *args: result)
        return client.post("/v1/needle/completions", json={"input": "right"})

    assert (
        response(
            {"success": True, "function_calls": [], "suppressed_calls": []}
        ).status_code
        == 200
    )
    assert (
        response({"success": False, "error_code": "input_overflow"}).status_code == 422
    )
    assert (
        response(
            {"function_calls": [{"name": "move", "arguments": {"direction": "up"}}]}
        ).status_code
        == 502
    )
    assert (
        response(
            {
                "function_calls": [
                    {"name": "move", "arguments": {"direction": "right"}}
                ],
                "validation": {"ungrounded": ["move.direction"]},
            }
        ).status_code
        == 422
    )


def test_runtime_keeps_loaded_agents_and_resets_queries(monkeypatch):
    import sys
    from types import SimpleNamespace

    created = []

    class FakeNeedle:
        def __init__(self, **kwargs):
            assert kwargs["stateless"] is True
            assert kwargs["generation"] == 3
            created.append(self)

        def complete(self, text, max_new_tokens):
            return {"function_calls": [], "text": text}

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "needle", SimpleNamespace(Needle=FakeNeedle))
    runtime = DecisionRuntime()
    runtime.ready = True
    runtime.complete("first", [{"name": "move"}])
    runtime.complete("second", [{"name": "move"}])
    assert len(created) == 1
    runtime.complete("third", [{"name": "jump"}])
    assert len(created) == 2
    assert runtime.requests["needle-v3"] == 3


def test_provider_disabled_and_auth_forwarding(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_DECISIONS_ENABLED", "false")
    assert public_decision_models() == []
    with pytest.raises(RuntimeError, match="decisions_disabled"):
        asyncio.run(DecisionProvider().request("GET", "health"))
    monkeypatch.setenv("LOCAL_LLM_DECISIONS_ENABLED", "true")
    monkeypatch.setenv("LOCAL_LLM_REQUIRE_AUTH", "true")
    monkeypatch.setenv("LOCAL_LLM_ACCESS_TOKEN", "test-secret")

    async def handler(request):
        assert request.headers["authorization"] == "Bearer test-secret"
        assert request.url.path == "/health"
        return httpx.Response(200, json={"warm": True})

    provider = DecisionProvider(transport=httpx.MockTransport(handler))
    assert asyncio.run(provider.request("GET", "health")).json()["warm"] is True


def test_provider_dispatches_to_each_model_process(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_DECISIONS_ENABLED", "true")
    monkeypatch.setenv("LOCAL_LLM_REQUIRE_AUTH", "false")
    monkeypatch.setenv("LOCAL_LLM_LAYA_BASE_URL", "http://laya.test:44530")
    monkeypatch.setenv("LOCAL_LLM_NEEDLE_BASE_URL", "http://needle.test:44531")
    calls = []

    async def handler(request):
        calls.append(request.url.host)
        return httpx.Response(
            200, json={"warm": True, "process_name": request.url.host.split(".")[0]}
        )

    provider = DecisionProvider(transport=httpx.MockTransport(handler))
    asyncio.run(provider.request("POST", "v1/systemone", {}))
    asyncio.run(provider.request("POST", "v1/needle/completions", {}))
    asyncio.run(provider.request("POST", "v1/chat/completions", {"model": "needle-v3"}))
    assert calls == ["laya.test", "needle.test", "needle.test"]
    states = asyncio.run(provider.request("GET", "health")).json()
    assert states["warm"] is True
    assert states["models"]["laya-multilingual"]["process_name"] == "laya"
    assert states["models"]["needle-v3"]["process_name"] == "needle"


def test_partial_health_does_not_claim_both_models_are_warm(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_DECISIONS_ENABLED", "true")
    monkeypatch.setenv("LOCAL_LLM_REQUIRE_AUTH", "false")
    monkeypatch.setenv("LOCAL_LLM_LAYA_BASE_URL", "http://laya.test")
    monkeypatch.setenv("LOCAL_LLM_NEEDLE_BASE_URL", "http://needle.test")

    async def handler(request):
        if request.url.host == "needle.test":
            raise httpx.ConnectError("stopped")
        return httpx.Response(200, json={"warm": True})

    response = asyncio.run(
        DecisionProvider(transport=httpx.MockTransport(handler)).request(
            "GET", "health"
        )
    )
    assert response.status_code == 503
    assert response.json()["warm"] is False
    assert response.json()["models"]["needle-v3"]["status"] == "unavailable"


@pytest.mark.parametrize("model", ["laya-multilingual", "needle-v3"])
def test_named_runtime_warms_only_its_own_model(monkeypatch, model):
    runtime = DecisionRuntime(model)
    warmed = []
    monkeypatch.setattr(
        runtime, "_warm_laya", lambda: warmed.append("laya-multilingual")
    )
    monkeypatch.setattr(runtime, "_warm_needle", lambda: warmed.append("needle-v3"))
    runtime.warmup()
    assert warmed == [model]
    assert set(runtime.health()["models"]) == {model}
    if model == "laya-multilingual":
        with pytest.raises(ValueError, match="does not serve Needle"):
            runtime.complete("move", [])
    else:
        with pytest.raises(ValueError, match="does not serve Laya"):
            runtime.predict("move", {})
