"""A single loopback API for the installed on-demand models."""

from collections.abc import Collection
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI

from api.auth import require_api_auth
from local_models import MODEL_IDS
from speech.common.errors import install_error_handlers

SPEECH_ROUTES = {
    "asr": {"/v1/audio/transcriptions"},
    "tts": {"/v1/audio/speech", "/v1/audio/voices"},
}


def create_app(models: Collection[str] | None = None) -> FastAPI:
    selected = set(MODEL_IDS if models is None else models)
    if not selected or selected.difference(MODEL_IDS):
        raise ValueError("Select at least one of asr, tts, and vlm")

    children = {}
    if "asr" in selected:
        from local_models.asr import create_asr_app

        children["asr"] = create_asr_app()
    if "tts" in selected:
        from local_models.tts import create_tts_app

        children["tts"] = create_tts_app()
    if "vlm" in selected:
        from local_models import vlm

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        async with AsyncExitStack() as stack:
            for name, child in children.items():
                await stack.enter_async_context(child.router.lifespan_context(child))
                if name == "asr" and not child.state.ready:
                    raise RuntimeError(f"ASR failed to load: {child.state.startup_error}")
            if "vlm" in selected:
                await stack.enter_async_context(vlm.lifespan())
            yield

    app = FastAPI(title="Local LLM Models", lifespan=lifespan, dependencies=[Depends(require_api_auth)])
    install_error_handlers(app)
    for name, child in children.items():
        routes = [route for route in child.router.routes if route.path in SPEECH_ROUTES[name]]
        app.include_router(APIRouter(routes=routes))
    if "vlm" in selected:
        app.include_router(vlm.router)

    ids = [model_id for kind, model_id in MODEL_IDS.items() if kind in selected]

    @app.get("/health")
    async def health():
        return {"status": "ok", "models": ids}

    @app.get("/v1/models")
    async def available_models():
        return {"object": "list", "data": [
            {"id": model_id, "object": "model", "owned_by": "local"} for model_id in ids
        ]}

    return app
