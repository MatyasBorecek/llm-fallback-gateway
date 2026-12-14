"""Builds provider instances from the config; providers without a required key are disabled."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass

import httpx

from llm_gateway.config import (
    AnthropicProviderConfig,
    GatewayConfig,
    MockProviderConfig,
    OpenAICompatProviderConfig,
)
from llm_gateway.providers.anthropic import AnthropicProvider
from llm_gateway.providers.base import Provider
from llm_gateway.providers.mock import MockProvider
from llm_gateway.providers.openai_compat import OpenAICompatProvider

log = logging.getLogger("llm_gateway.providers")


@dataclass(frozen=True, slots=True)
class ProviderEntry:
    name: str
    type: str
    models: tuple[str, ...]
    provider: Provider | None
    disabled_reason: str | None = None

    @property
    def enabled(self) -> bool:
        return self.provider is not None


class ProviderRegistry:
    def __init__(self, entries: Mapping[str, ProviderEntry]) -> None:
        self._entries = dict(entries)

    @classmethod
    def from_config(
        cls,
        config: GatewayConfig,
        client: httpx.AsyncClient,
        env: Mapping[str, str] | None = None,
    ) -> ProviderRegistry:
        env = os.environ if env is None else env
        entries: dict[str, ProviderEntry] = {}
        for name, cfg in config.providers.items():
            models = tuple(cfg.models)
            provider: Provider | None = None
            reason: str | None = None
            if isinstance(cfg, MockProviderConfig):
                provider = MockProvider(name, cfg)
            elif isinstance(cfg, OpenAICompatProviderConfig):
                key = env.get(cfg.api_key_env, "") if cfg.api_key_env else None
                if cfg.api_key_env and not key:
                    reason = f"environment variable {cfg.api_key_env} is not set"
                else:
                    provider = OpenAICompatProvider(name, cfg, client, key or None)
            elif isinstance(cfg, AnthropicProviderConfig):
                key = env.get(cfg.api_key_env, "")
                if not key:
                    reason = f"environment variable {cfg.api_key_env} is not set"
                else:
                    provider = AnthropicProvider(name, cfg, client, key)
            if provider is None:
                log.warning("provider_disabled", extra={"provider": name, "reason": reason})
            entries[name] = ProviderEntry(name, cfg.type, models, provider, reason)
        return cls(entries)

    def get(self, name: str) -> ProviderEntry | None:
        return self._entries.get(name)

    def entries(self) -> list[ProviderEntry]:
        return list(self._entries.values())

    def any_enabled(self) -> bool:
        return any(e.enabled for e in self._entries.values())
