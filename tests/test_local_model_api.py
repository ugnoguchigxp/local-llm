import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from local_models import MODEL_IDS
from local_models.catalog import (
    CATALOG,
    CHAT,
    EMBEDDINGS,
    OCR,
    RESPONSES,
    RURI,
    SPEECH,
    TRANSCRIBE,
    Model,
)
from local_models.gateway import create_gateway
from local_models.pool import WorkerPool


@pytest.fixture
def workers(monkeypatch):
    events = []
    monkeypatch.setenv("LOCAL_LLM_REQUIRE_AUTH", "false")
    monkeypatch.setattr(Model, "installed", lambda self: True)

    @asynccontextmanager
    async def start(name):
        events.append(("start", name))

        def handler(request):
            assert "authorization" not in request.headers
            if request.url.path == TRANSCRIBE:
                assert b'filename="clip.wav"' in request.content
                assert b"test audio" in request.content
                return httpx.Response(200, json={"text": "test"})
            if request.url.path == OCR:
                assert request.content == b"test image"
                return httpx.Response(200, json={"model": name})
            body = json.loads(request.content)
            if body.get("stream"):
                return httpx.Response(
                    200, headers={"Content-Type": "text/event-stream"}, content=b"data: [DONE]\n\n"
                )
            if request.url.path == SPEECH:
                return httpx.Response(200, headers={"Content-Type": "audio/wav"}, content=b"RIFF")
            if name == RURI:
                return httpx.Response(422, json={"detail": "missing input"})
            return httpx.Response(200, json=body)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://test"
        ) as client:
            try:
                yield SimpleNamespace(returncode=None), client
            finally:
                events.append(("stop", name))

    monkeypatch.setattr("local_models.pool.start_worker", start)
    return events


def test_catalog_auth_and_validation_do_not_load_weights(workers, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_REQUIRE_AUTH", "true")
    monkeypatch.setenv("LOCAL_LLM_ACCESS_TOKEN", "unit-test")
    with TestClient(create_gateway()) as client:
        assert client.get("/v1/models").status_code == 401
        assert client.post(CHAT, json={"model": MODEL_IDS["vlm"]}).status_code == 401
        client.headers["Authorization"] = "Bearer unit-test"
        data = client.get("/v1/models").json()["data"]
        assert {model["id"] for model in data} == set(CATALOG)
        assert client.get("/health").json()["loaded"] == []
        assert client.post(CHAT, json={"model": "../model"}).status_code == 404
        assert client.post(CHAT, json={"model": RURI}).status_code == 400
        assert client.post(CHAT, json={"model": []}).status_code == 400
        assert client.post(CHAT, content=b"{").status_code == 400
        assert client.post(OCR, json={"model": "pp-ocrv6-medium"}).status_code == 400
        assert client.post(TRANSCRIBE, json={}).status_code == 415
        for path, model in [
            (CHAT, "ornith-1.0-9b-gguf-q4km"),
            (CHAT, "laya-multilingual"),
            (CHAT, "needle-v3"),
            (EMBEDDINGS, "ruri-v3-30m"),
            (EMBEDDINGS, "multilingual-e5-small"),
            (EMBEDDINGS, "ruri-v3-reranker-310m"),
            (SPEECH, "qwen3-tts-0.6b-custom-voice"),
        ]:
            assert client.post(path, json={"model": model}).status_code == 404
        for path in ("/v1/systemone", "/v1/needle/completions", "/v1/rerank"):
            assert client.post(path, json={}).status_code == 404
        assert workers == []


def test_missing_model_is_not_advertised(workers, monkeypatch):
    monkeypatch.setattr(Model, "installed", lambda self: self is CATALOG[RURI])
    with TestClient(create_gateway()) as client:
        assert client.get("/health").json()["models"] == [RURI]
        assert client.post(CHAT, json={}).status_code == 404
        assert client.post(EMBEDDINGS, json={"model": "unavailable"}).status_code == 404
    assert not workers


def test_forwarding_streaming_and_worker_reuse(workers):
    vlm = MODEL_IDS["vlm"]
    with TestClient(create_gateway()) as client:
        client.headers["Authorization"] = "Bearer client-only"
        request = {"model": vlm, "input": "test", "store": True}
        assert client.post(RESPONSES, json=request).json()["store"] is False
        assert client.post(CHAT, json={"model": vlm, "stream": True}).text == "data: [DONE]\n\n"
        assert workers == [("start", vlm)]
        asr = MODEL_IDS["asr"]
        result = client.post(
            TRANSCRIBE, files={"file": ("clip.wav", b"test audio")}, data={"model": asr}
        )
        assert result.json() == {"text": "test"}
        assert workers == [("start", vlm), ("stop", vlm), ("start", asr)]
        assert client.get("/health").json()["loaded"] == [asr]
        assert client.post(EMBEDDINGS, json={"model": RURI}).status_code == 422
        tts = client.post(SPEECH, json={"input": "test"})
        assert tts.headers["content-type"] == "audio/wav"
        assert tts.content == b"RIFF"
    assert {name for action, name in workers if action == "stop"} == {
        vlm,
        asr,
        RURI,
        MODEL_IDS["tts"],
    }


def test_file_routes_and_examples(workers):
    with TestClient(create_gateway()) as client:
        paths = client.get("/openapi.json").json()["paths"]
        form = paths[OCR]["post"]["requestBody"]["content"]["multipart/form-data"]
        assert form["schema"]["properties"]["model"]["enum"] == ["pp-ocrv6-medium"]
        assert "examples" in paths[CHAT]["post"]["requestBody"]["content"]["application/json"]
        response = client.post(
            TRANSCRIBE,
            files={"file": ("clip.wav", b"test audio")},
            data={"model": MODEL_IDS["asr"], "language": "ja"},
        )
        assert response.json() == {"text": "test"}
        response = client.post(
            OCR, files={"file": ("clip.png", b"test image")}, data={"model": "pp-ocrv5-server"}
        )
        assert response.status_code == 404
        response = client.post(
            OCR, files={"file": ("clip.png", b"test image")}, data={"model": "pp-ocrv6-medium"}
        )
        assert response.json()["model"] == "pp-ocrv6-medium"


def test_reaper_never_unloads_an_active_model(workers):
    async def check():
        pool = WorkerPool(0.02)
        async with pool.lifespan(None):
            async with pool.use(RURI):
                await asyncio.sleep(0.06)
                assert pool.loaded == [RURI]
            async with asyncio.timeout(1):
                while pool.loaded:
                    await asyncio.sleep(0.01)
        assert workers == [("start", RURI), ("stop", RURI)]

    asyncio.run(check())
