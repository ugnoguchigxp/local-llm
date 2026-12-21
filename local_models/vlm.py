"""Expose the installed VLM through MLX-VLM's OpenAI chat handler."""

import base64
import io
import json
from contextlib import asynccontextmanager

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from mlx_vlm.server.app import get_cached_model, unload_model_sync
from mlx_vlm.server.openai import chat_completions_endpoint, responses_endpoint
from mlx_vlm.server.responses_state import (
    _normalize_response_input,
    _response_items_to_chat,
)
from mlx_vlm.server.schemas import ChatRequest, OpenAIRequest
from PIL import Image

from local_models import MODEL_IDS, VLM_PATH

router = APIRouter()
MODEL = MODEL_IDS["vlm"]
IMAGE_PREFIXES = ("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")


@asynccontextmanager
async def lifespan():
    if not (VLM_PATH / "model.safetensors").is_file():
        raise FileNotFoundError(f"VLM weights are missing at {VLM_PATH}")
    try:
        get_cached_model(str(VLM_PATH), None)
        yield
    finally:
        unload_model_sync()


def _check_images(chat: ChatRequest) -> None:
    for message in chat.messages:
        if not isinstance(message.content, list):
            continue
        for part in message.content:
            if part["type"] in {"text", "input_text"}:
                continue
            if part["type"] == "image_url":
                url = part["image_url"]["url"]
            elif part["type"] == "input_image":
                url = part["image_url"]
            else:
                raise HTTPException(400, "This VLM accepts text and embedded images")
            _check_image(url)


def _check_image(url: str) -> None:
    if not isinstance(url, str) or not url.startswith(IMAGE_PREFIXES):
        raise HTTPException(400, "Use a base64 PNG, JPEG, or WebP image data URL")
    try:
        encoded = url.partition(",")[2]
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
            image.verify()
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "Invalid embedded image") from error


async def _stream_with_model(events):
    async for event in events:
        if isinstance(event, str) and "data: {" in event:
            prefix, _, data = event.partition("data: ")
            payload = json.loads(data)
            response = payload.get("response", payload)
            if "model" in response:
                response["model"] = MODEL
                event = f"{prefix}data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        yield event


@router.post("/v1/chat/completions")
async def chat_completions(chat: ChatRequest, request: Request):
    if chat.model != MODEL or chat.adapter_path is not None:
        raise HTTPException(400, f"Use model {MODEL}")
    _check_images(chat)
    local_request = chat.model_copy(update={"model": str(VLM_PATH), "adapter_path": None})
    return _public_model(await chat_completions_endpoint(local_request, request))


@router.post("/v1/responses")
async def responses(body: OpenAIRequest, request: Request):
    if body.model != MODEL or body.adapter_path is not None:
        raise HTTPException(400, f"Use model {MODEL}")
    if body.previous_response_id:
        raise HTTPException(400, "Send the conversation in input. This API is stateless.")
    _, images = _response_items_to_chat(_normalize_response_input(body.input))
    for image in images:
        _check_image(image)
    # The native handler reads the cached JSON on the Starlette request.
    payload = await request.json()
    payload.update(model=str(VLM_PATH), adapter_path=None, store=False)
    return _public_model(await responses_endpoint(request))


def _public_model(result):
    if isinstance(result, StreamingResponse):
        result.body_iterator = _stream_with_model(result.body_iterator)
        return result
    return result.model_copy(update={"model": MODEL})
