"""Loopback entry point for the installed models, independent of cloud providers."""

from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.datastructures import UploadFile

from api.auth import require_api_auth
from local_models import MODEL_IDS
from local_models.catalog import (
    CATALOG,
    OCR,
    RESPONSES,
    SPEECH,
    TRANSCRIBE,
    VOICES,
)
from local_models.examples import SUMMARIES, request_schema
from local_models.pool import WorkerPool
from speech.common.errors import install_error_handlers

DEFAULTS = {SPEECH: MODEL_IDS["tts"]}


async def _target(request: Request, path: str):
    if path == OCR:
        async with request.form(max_files=1, max_fields=2) as form:
            name, file = form.get("model"), form.get("file")
            if not isinstance(name, str) or not isinstance(file, UploadFile):
                raise HTTPException(400, "Send multipart fields model and file")
            limit = 20 * 1024**2
            data = await file.read(limit + 1)
            if len(data) > limit:
                raise HTTPException(413, "OCR file exceeds 20 MiB")
            return name, {"content": data, "headers": {"content-type": "application/octet-stream"}}
    if path == TRANSCRIBE:
        # The ASR app validates the multipart model field and limits upload size.
        content_type = request.headers.get("content-type", "")
        if not content_type.lower().startswith("multipart/form-data"):
            raise HTTPException(415, "Send audio as multipart/form-data")
        return MODEL_IDS["asr"], {
            "content": request.stream(),
            "headers": {"content-type": content_type},
        }
    if path == VOICES:
        return request.query_params.get("model", MODEL_IDS["tts"]), {}
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(400, "Invalid JSON") from exc
    if not isinstance(body, dict):
        raise HTTPException(400, "Expected a JSON object")
    name = body.get("model", DEFAULTS.get(path))
    if not isinstance(name, str) or not name:
        raise HTTPException(400, "Specify a model from GET /v1/models")
    if path == RESPONSES:
        if body.get("previous_response_id"):
            raise HTTPException(400, "Provide the conversation in input. This API is stateless.")
        body["store"] = False
    return name, {"json": body}


def create_gateway(idle_seconds: int = 120) -> FastAPI:
    pool = WorkerPool(idle_seconds)
    models = {name: spec for name, spec in CATALOG.items() if spec.installed()}
    if not models:
        raise RuntimeError("No installed model runtimes found")
    app = FastAPI(
        title="Local Model API", lifespan=pool.lifespan, dependencies=[Depends(require_api_auth)]
    )
    install_error_handlers(app)

    @app.get("/health", summary="APIと読み込み済みモデルの確認")
    async def health():
        return {
            "status": "ok",
            "models": list(models),
            "loaded": pool.loaded,
            "idle_seconds": idle_seconds,
        }

    @app.get("/v1/models", summary="利用可能なモデルと対応APIの一覧")
    async def available_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "local",
                    "endpoints": spec.endpoints,
                }
                for name, spec in models.items()
            ],
        }

    async def upstream(request: Request):
        path = request.scope["route"].path
        name, kwargs = await _target(request, path)
        if name not in models:
            raise HTTPException(404, "Model not installed. See GET /v1/models")
        if path not in models[name].endpoints:
            raise HTTPException(400, f"{name} does not support {path}")
        try:
            async with (
                pool.use(name) as client,
                client.stream(request.method, path, **kwargs) as response,
            ):
                yield response
        except httpx.TimeoutException as exc:
            raise HTTPException(504, f"{name} timed out") from exc
        except (OSError, httpx.TransportError) as exc:
            raise HTTPException(503, f"{name} is unavailable") from exc

    async def forward(response: Annotated[httpx.Response, Depends(upstream, scope="request")]):
        # A request-scoped dependency holds the model lease until streaming ends.
        headers = {
            key: value
            for key, value in response.headers.items()
            if key.startswith("x-") or key in ("content-type", "cache-control", "retry-after")
        }
        return StreamingResponse(
            response.aiter_bytes(), status_code=response.status_code, headers=headers
        )

    for path in sorted({path for model in models.values() for path in model.endpoints}):
        names = [name for name, model in models.items() if path in model.endpoints]
        app.add_api_route(
            path,
            forward,
            methods=["GET" if path == VOICES else "POST"],
            summary=SUMMARIES[path],
            description=" / ".join(names),
            openapi_extra=request_schema(path, names),
        )
    return app
