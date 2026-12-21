import httpx
from fastapi.testclient import TestClient

from api.main import app


def test_gateway_routes_decisions_when_chat_inference_disabled(monkeypatch):
    monkeypatch.setenv("LOCAL_INFERENCE_ENABLED", "false")
    monkeypatch.setenv("LOCAL_LLM_DECISIONS_ENABLED", "true")
    monkeypatch.setenv("LOCAL_LLM_REQUIRE_AUTH", "false")
    monkeypatch.setenv("LOCAL_LLM_COMMANDCODE_ENABLED", "false")
    calls = []

    async def request(self, method, endpoint, payload):
        calls.append((method, endpoint, payload))
        return httpx.Response(200, json={"warm": True})

    monkeypatch.setattr("core.decision_provider.DecisionProvider.request", request)
    client = TestClient(app)
    response = client.get("/v1/models")
    assert {model["id"] for model in response.json()["data"]} == {
        "laya-multilingual",
        "needle-v3",
    }
    assert client.get("/v1/decisions/status").json() == {"warm": True}
    assert (
        client.post(
            "/v1/systemone", json={"state": "right", "questions": {}}
        ).status_code
        == 200
    )
    assert (
        client.post("/v1/needle/completions", json={"input": "right"}).status_code
        == 200
    )
    assert (
        client.post(
            "/v1/chat/completions", json={"model": "needle-v3", "messages": []}
        ).status_code
        == 200
    )
    assert calls[-1][1] == "v1/chat/completions"
    assert (
        client.post(
            "/v1/responses", json={"model": "needle-v3", "input": "right"}
        ).status_code
        == 400
    )


def test_gateway_unavailable_and_disabled_are_explicit(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_REQUIRE_AUTH", "false")
    monkeypatch.setenv("LOCAL_LLM_DECISIONS_ENABLED", "false")
    client = TestClient(app)
    assert (
        client.post("/v1/needle/completions", json={"input": "right"}).status_code
        == 404
    )
    monkeypatch.setenv("LOCAL_LLM_DECISIONS_ENABLED", "true")

    async def request(*args):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr("core.decision_provider.DecisionProvider.request", request)
    assert client.get("/v1/decisions/status").status_code == 503
