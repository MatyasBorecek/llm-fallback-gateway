"""GET /v1/models: profiles and targets usable by the calling token."""

from __future__ import annotations

from fastapi import APIRouter

from llm_gateway.api.deps import GatewayDep, TokenDep
from llm_gateway.router import PROFILE_PREFIX
from llm_gateway.schemas import (
    ErrorBody,
    ModelEntry,
    ModelsResponse,
    ProfileInfo,
    ProviderInfo,
    TargetState,
)

router = APIRouter(tags=["models"])


@router.get(
    "/v1/models",
    response_model=ModelsResponse,
    responses={401: {"model": ErrorBody}, 429: {"model": ErrorBody}},
    summary="List profiles, providers and circuit states",
)
async def list_models(token: TokenDep, gw: GatewayDep) -> ModelsResponse:
    """`data` lists the values the token may send in `model`; profiles first."""
    # Tokens without `*` only see providers, models and circuits used by their profiles' chains.
    data: list[ModelEntry] = []
    profiles: list[ProfileInfo] = []
    visible: set[str] | None = None if token.allows_direct else set()
    for name, profile in gw.config.profiles.items():
        if not token.allows_profile(name):
            continue
        if visible is not None:
            visible.update(e.target for e in profile.chain)
        data.append(ModelEntry(id=f"{PROFILE_PREFIX}{name}", owned_by="gateway", kind="profile"))
        profiles.append(
            ProfileInfo(
                name=name,
                deadline_s=profile.deadline_s,
                chain=[e.target for e in profile.chain],
            )
        )
    providers: list[ProviderInfo] = []
    for entry in gw.registry.entries():
        models = [m for m in entry.models if visible is None or f"{entry.name}/{m}" in visible]
        if not models:
            continue
        providers.append(
            ProviderInfo(name=entry.name, type=entry.type, enabled=entry.enabled, models=models)
        )
        if token.allows_direct and entry.enabled:
            data.extend(
                ModelEntry(id=f"{entry.name}/{m}", owned_by=entry.name, kind="target")
                for m in models
            )
    circuits = [
        TargetState(target=f"{p}/{m}", circuit=state.value)
        for (p, m), state in sorted(gw.circuits.states().items())
        if visible is None or f"{p}/{m}" in visible
    ]
    return ModelsResponse(data=data, providers=providers, profiles=profiles, circuits=circuits)
