"""Gateway configuration: YAML file for structure, environment variables for secrets."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_UNGRANTABLE = re.compile(r"[\s|;:]")
DEFAULT_CONFIG_PATH = "/etc/llm-gateway/gateway.yaml"


class ConfigError(Exception):
    """Configuration file is missing, unreadable or invalid."""


def _check_base_url(url: str) -> str:
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError as exc:
        raise ValueError(f"base_url {url!r} is not a valid URL") from exc
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError(f"base_url {url!r} must be an http:// or https:// URL with a host")
    return url


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


MockErrorKind = Literal[
    "server_error", "timeout", "rate_limited", "connect", "auth", "bad_request", "protocol"
]


class MockProviderConfig(_Strict):
    type: Literal["mock"]
    models: list[str] = Field(default_factory=lambda: ["mock-1"], min_length=1)
    first_token_ms: int = Field(default=100, ge=0)
    jitter_ms: int = Field(default=0, ge=0)
    tokens: int = Field(default=20, ge=1)
    inter_token_ms: int = Field(default=20, ge=0)
    error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    error_kind: MockErrorKind = "server_error"
    fail_after_tokens: int | None = Field(
        default=None, ge=1, description="Streaming only: fail after this many chunks."
    )
    seed: int | None = None


class OpenAICompatProviderConfig(_Strict):
    type: Literal["openai_compat"]
    base_url: str
    api_key_env: str | None = None
    models: list[str] = Field(min_length=1)

    _valid_url = field_validator("base_url")(_check_base_url)


class AnthropicProviderConfig(_Strict):
    type: Literal["anthropic"]
    base_url: str = "https://api.anthropic.com"
    api_key_env: str = "ANTHROPIC_API_KEY"
    api_version: str = "2023-06-01"
    default_max_tokens: int = Field(default=1024, ge=1)
    models: list[str] = Field(min_length=1)

    _valid_url = field_validator("base_url")(_check_base_url)


ProviderConfig = Annotated[
    MockProviderConfig | OpenAICompatProviderConfig | AnthropicProviderConfig,
    Field(discriminator="type"),
]


def split_target(target: str) -> tuple[str, str]:
    """`provider/model` -> (provider, model). The model part may contain `/` or `:`."""
    provider, sep, model = target.partition("/")
    if not sep or not provider or not model:
        raise ValueError(f"target must look like '<provider>/<model>', got {target!r}")
    return provider, model


class ChainEntry(_Strict):
    target: str
    timeout_s: float = Field(gt=0, le=600)


class ProfileConfig(_Strict):
    deadline_s: float = Field(default=30.0, gt=0, le=600)
    chain: list[ChainEntry] = Field(min_length=1)


class CircuitConfig(_Strict):
    failure_threshold: int = Field(default=5, ge=1)
    open_seconds: float = Field(default=30.0, gt=0)


class RateLimitConfig(_Strict):
    requests_per_minute: float = Field(gt=0)
    burst: int = Field(ge=1)


class GatewayConfig(_Strict):
    providers: dict[str, ProviderConfig] = Field(min_length=1)
    profiles: dict[str, ProfileConfig] = Field(default_factory=dict)
    circuit: CircuitConfig = Field(default_factory=CircuitConfig)
    rate_limits: dict[str, RateLimitConfig] = Field(
        default_factory=lambda: {"default": RateLimitConfig(requests_per_minute=60, burst=20)}
    )
    direct_deadline_s: float = Field(
        default=30.0, gt=0, le=600, description="Deadline for direct `provider/model` requests."
    )

    @model_validator(mode="after")
    def _check_references(self) -> GatewayConfig:
        for name in self.providers:
            if "/" in name or ":" in name or not name:
                raise ValueError(f"provider name {name!r} must not contain '/' or ':'")
        for pname, profile in self.profiles.items():
            if not pname or _UNGRANTABLE.search(pname):
                raise ValueError(
                    f"profile name {pname!r} must not be empty or contain whitespace, "
                    "'|', ';' or ':' (they separate fields in GATEWAY_API_KEYS)"
                )
            for entry in profile.chain:
                provider, model = split_target(entry.target)
                if provider not in self.providers:
                    raise ValueError(f"profile {pname!r}: unknown provider {provider!r}")
                if model not in self.providers[provider].models:
                    raise ValueError(
                        f"profile {pname!r}: model {model!r} is not listed for provider "
                        f"{provider!r}"
                    )
        return self


class Settings(BaseSettings):
    """Process settings read from environment variables."""

    model_config = SettingsConfigDict(env_prefix="GATEWAY_", extra="ignore")

    config: str = Field(default=DEFAULT_CONFIG_PATH, description="Path to the YAML config.")
    api_keys: str = Field(default="", description="Token entries, see auth.parse_api_keys.")
    log_level: str = "INFO"
    stream_ping_s: float = Field(default=15.0, gt=0)
    stream_early_headers: bool = Field(
        default=False,
        description="Streaming: send the 200 response and `: ping` comments before a target "
        "answers. Failures then arrive as an `event: error` instead of an HTTP status.",
    )
    stream_max_s: float = Field(
        default=600.0,
        gt=0,
        description="Streaming: maximum total duration of one stream, from request start.",
    )


def parse_config(data: object) -> GatewayConfig:
    if not isinstance(data, dict):
        raise ConfigError("config root must be a mapping")
    try:
        return GatewayConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid config: {exc}") from exc


def load_config(path: str | Path) -> GatewayConfig:
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config {p}: {exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"cannot parse YAML in {p}: {exc}") from exc
    return parse_config(data)
