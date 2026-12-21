from __future__ import annotations

from typing import Any

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from core.decision_provider import DecisionProvider

router = APIRouter(tags=["decisions"])


async def proxy_decisions(
    endpoint: str, payload: dict[str, Any] | None = None, *, method: str = "POST"
):
    try:
        upstream = await DecisionProvider().request(method, endpoint, payload)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=404, detail={"code": "decisions_disabled"}
        ) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504, detail={"code": "decisions_timeout"}
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503, detail={"code": "decisions_unavailable"}
        ) from exc
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type="application/json",
    )


@router.get("/v1/decisions/status")
async def decisions_status():
    return await proxy_decisions("health", method="GET")


@router.post("/v1/systemone")
async def systemone(payload: dict[str, Any]):
    return await proxy_decisions("v1/systemone", payload)


@router.post("/v1/needle/completions")
async def needle_completions(payload: dict[str, Any]):
    return await proxy_decisions("v1/needle/completions", payload)
