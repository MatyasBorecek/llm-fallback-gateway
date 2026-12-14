"""Request and response models of the public API (OpenAI-compatible subset)."""

from __future__ import annotations

import time
import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_MESSAGES = 100
MAX_TOKENS_LIMIT = 4096
MAX_BODY_BYTES = 256 * 1024

Role = Literal["system", "user", "assistant"]


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


def now_ts() -> int:
    return int(time.time())


class Message(BaseModel):
    role: Role
    content: str


class ChatRequest(BaseModel):
    """Body of POST /v1/chat/completions. Unknown OpenAI fields are accepted and ignored."""

    model_config = ConfigDict(extra="ignore")

    model: str = Field(
        min_length=1,
        max_length=200,
        description="`profile:<name>` or `<provider>/<model>`.",
        examples=["profile:default"],
    )
    messages: list[Message] = Field(min_length=1, max_length=MAX_MESSAGES)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=MAX_TOKENS_LIMIT)


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def of(cls, prompt: int, completion: int) -> Usage:
        return cls(
            prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
        )


class Attempt(BaseModel):
    target: str
    outcome: str = Field(
        description="`ok`, an error class, `disabled`, `circuit_open` or `deadline`."
    )
    ms: int | None = None


class GatewayInfo(BaseModel):
    profile: str | None
    provider: str
    attempts: list[Attempt]


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class Choice(BaseModel):
    index: int = 0
    message: AssistantMessage
    finish_reason: str | None = "stop"


class ChatResponse(BaseModel):
    id: str = Field(default_factory=new_completion_id)
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=now_ts)
    model: str
    choices: list[Choice]
    usage: Usage = Field(default_factory=Usage)
    gateway: GatewayInfo | None = None

    @property
    def content(self) -> str:
        return self.choices[0].message.content if self.choices else ""


class ChunkDelta(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None


class ChunkChoice(BaseModel):
    index: int = 0
    delta: ChunkDelta
    finish_reason: str | None = None


class ChatChunk(BaseModel):
    id: str = Field(default_factory=new_completion_id)
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=now_ts)
    model: str
    choices: list[ChunkChoice]
    usage: Usage | None = None

    @classmethod
    def text(
        cls,
        model: str,
        content: str | None,
        finish_reason: str | None = None,
        usage: Usage | None = None,
    ) -> ChatChunk:
        return cls(
            model=model,
            choices=[ChunkChoice(delta=ChunkDelta(content=content), finish_reason=finish_reason)],
            usage=usage,
        )


class ErrorDetail(BaseModel):
    type: str
    message: str
    request_id: str | None = None
    attempts: list[Attempt] = Field(default_factory=list)


class ErrorBody(BaseModel):
    error: ErrorDetail


class ModelEntry(BaseModel):
    """One value usable in the `model` field of a chat request."""

    id: str
    object: Literal["model"] = "model"
    owned_by: str
    kind: Literal["profile", "target"]


class TargetState(BaseModel):
    target: str
    circuit: Literal["closed", "half_open", "open"]


class ProviderInfo(BaseModel):
    name: str
    type: str
    enabled: bool
    models: list[str]


class ProfileInfo(BaseModel):
    name: str
    deadline_s: float
    chain: list[str]


class ModelsResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelEntry]
    providers: list[ProviderInfo]
    profiles: list[ProfileInfo]
    circuits: list[TargetState]
