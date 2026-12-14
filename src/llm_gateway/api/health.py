"""Liveness, readiness and Prometheus metrics endpoints (no authentication)."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from llm_gateway.state import Gateway

router = APIRouter(tags=["operations"])


@router.get("/healthz", summary="Liveness")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz", summary="Readiness", responses={503: {"description": "Not ready."}})
async def readyz(request: Request) -> JSONResponse:
    """Ready when the config is loaded and at least one provider is enabled."""
    gw = getattr(request.app.state, "gateway", None)
    if isinstance(gw, Gateway) and gw.registry.any_enabled():
        enabled = [e.name for e in gw.registry.entries() if e.enabled]
        return JSONResponse({"status": "ready", "providers": enabled})
    return JSONResponse({"status": "not_ready"}, status_code=503)


@router.get("/metrics", summary="Prometheus metrics", response_class=Response)
async def prometheus_metrics(request: Request) -> Response:
    gw = getattr(request.app.state, "gateway", None)
    if isinstance(gw, Gateway):
        gw.router.publish_all_states()
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
