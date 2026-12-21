from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError

from api.auth import require_api_auth
from api.schemas import (
    ChatCompletionRequest,
    create_completion_id,
    create_tool_call_id,
    now_epoch,
)
from api.tool_contract import resolve_tool_choice, validate_tool_arguments
from core.decision_provider import LAYA_MODEL_ID, NEEDLE_MODEL_ID
from decisions.runtime import DEFAULT_TOOLS, DecisionRuntime

runtime = DecisionRuntime(os.getenv("DECISIONS_MODEL") or None)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.warmup()
    try:
        yield
    finally:
        runtime.close()


app = FastAPI(title="local-llm Warm Decision API", lifespan=lifespan)


class DecisionRequest(BaseModel):
    model: Literal["laya-multilingual"] = LAYA_MODEL_ID
    state: str | dict[str, Any] | list[Any]
    questions: dict[str, dict[str, Any]] = Field(min_length=1)
    max_len: int = Field(default=1024, ge=32, le=8192)


class NeedleRequest(BaseModel):
    model: Literal["needle-v3"] = NEEDLE_MODEL_ID
    input: str = Field(min_length=1, max_length=32768)
    tools: list[dict[str, Any]] = Field(
        default_factory=lambda: DEFAULT_TOOLS, min_length=1, max_length=64
    )
    system: str = Field(default="", max_length=8192)
    max_new_tokens: int = Field(default=256, ge=1, le=1024)


def invoke(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503 if str(exc) == "decision_models_not_ready" else 400,
            detail=str(exc),
        ) from exc


@app.get("/health")
def health():
    return runtime.health()


@app.get("/v1/models", dependencies=[Depends(require_api_auth)])
def models():
    return {
        "object": "list",
        "data": [
            {
                "id": model,
                "object": "model",
                "created": 0,
                "owned_by": "local-decisions",
            }
            for model in runtime.models
        ],
    }


@app.post("/v1/systemone", dependencies=[Depends(require_api_auth)])
def systemone(request: DecisionRequest):
    return invoke(runtime.predict, request.state, request.questions, request.max_len)


def normalize_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = [tool.get("function", tool) for tool in tools]
    names = set()
    for tool in normalized:
        if (
            not isinstance(tool, dict)
            or not isinstance(tool.get("name"), str)
            or not tool["name"]
        ):
            raise HTTPException(status_code=400, detail="Each tool requires a name")
        if tool["name"] in names:
            raise HTTPException(status_code=400, detail="Tool names must be unique")
        names.add(tool["name"])
        if not isinstance(tool.get("parameters"), dict):
            raise HTTPException(status_code=400, detail="Each tool requires parameters")
    return normalized


def needle_result(request: NeedleRequest):
    tools = normalize_tools(request.tools)
    result = invoke(
        runtime.complete, request.input, tools, request.system, request.max_new_tokens
    )
    if result.get("success") is False:
        raise HTTPException(
            status_code=422,
            detail={
                "code": result.get("error_code") or "needle_inference_failed",
                "message": result.get("error"),
            },
        )
    wrapped = [{"type": "function", "function": tool} for tool in tools]
    for call in result.get("function_calls", []):
        error = validate_tool_arguments(call, wrapped)
        if error:
            raise HTTPException(
                status_code=502,
                detail={"code": "invalid_tool_arguments", "message": error},
            )
    if result.get("validation", {}).get("ungrounded") and result.get("function_calls"):
        raise HTTPException(
            status_code=422,
            detail={
                "code": "ungrounded_tool_arguments",
                "validation": result["validation"],
            },
        )
    return result


@app.post("/v1/needle/completions", dependencies=[Depends(require_api_auth)])
def needle_completions(request: NeedleRequest):
    return needle_result(request)


@app.post("/v1/chat/completions", dependencies=[Depends(require_api_auth)])
def chat_completions(request: ChatCompletionRequest):
    if request.model not in runtime.models:
        raise HTTPException(status_code=404, detail="Unknown decision model")
    if request.stream:
        raise HTTPException(
            status_code=400, detail="Decision models support stream=false only"
        )
    if not request.messages or request.messages[-1].role != "user":
        raise HTTPException(
            status_code=400, detail="The final message must be a user message"
        )
    if any(not isinstance(message.content, str) for message in request.messages):
        raise HTTPException(
            status_code=400, detail="Decision models accept text messages only"
        )
    # Chat compatibility is stateless: combine context explicitly and return calls without executing them.
    text = "\n".join(
        message.content for message in request.messages if message.role != "system"
    )
    system = "\n".join(
        message.content for message in request.messages if message.role == "system"
    )
    if request.model == LAYA_MODEL_ID:
        if request.tools:
            raise HTTPException(
                status_code=400, detail="Laya takes questions, not tools"
            )
        extra = request.model_extra or {}
        if not extra.get("questions"):
            raise HTTPException(
                status_code=400,
                detail="Laya requires a questions field; use /v1/systemone for typed decisions",
            )
        try:
            native_request = DecisionRequest(
                state={"system": system, "text": text},
                questions=extra["questions"],
                max_len=extra.get("max_len", 1024),
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=422, detail=exc.errors(include_context=False)
            ) from exc
        result = systemone(native_request)
        message = {
            "role": "assistant",
            "content": json.dumps(result["answers"], ensure_ascii=False),
        }
        finish_reason = "stop"
    else:
        tools = [
            tool.model_dump(mode="json", exclude_none=True)
            for tool in request.tools or []
        ]
        tools, _, mode, error = resolve_tool_choice(tools, request.tool_choice)
        if error or not tools:
            raise HTTPException(
                status_code=400,
                detail=error
                or "Needle requires tools and tool_choice=auto|required|a named function",
            )
        result = needle_result(
            NeedleRequest(
                input=text,
                tools=tools,
                system=system,
                max_new_tokens=min(max(request.max_tokens, 1), 1024),
            )
        )
        calls = result.get("function_calls", [])
        if not calls and mode in {"required", "forced"}:
            raise HTTPException(
                status_code=422, detail={"code": "required_tool_call_missing"}
            )
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": create_tool_call_id(),
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                    },
                }
                for call in calls
            ],
        }
        finish_reason = "tool_calls" if calls else "stop"
    usage = result.get("usage", {})
    prompt_tokens = int(usage.get("input_tokens", result.get("prefill_tokens", 0)))
    completion_tokens = int(usage.get("output_tokens", result.get("decode_tokens", 0)))
    return {
        "id": create_completion_id(),
        "object": "chat.completion",
        "created": now_epoch(),
        "model": request.model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "decision": result,
    }
