# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `GATEWAY_STREAM_EARLY_HEADERS` (default `false`): start the SSE response and send `: ping`
  comments before any target answered; chain failures then arrive as `event: error` with the
  HTTP code in `status`. Route errors (401, 403, 404, 422, 429) keep their HTTP status.
- `GATEWAY_STREAM_MAX_S` (default `600`): maximum stream duration from request start. A longer
  stream ends with `event: error` of type `stream_max_duration` and `[DONE]`, without charging
  the circuit breaker.

## [0.1.0] - 2026-12

### Added

- OpenAI-compatible `POST /v1/chat/completions` with JSON and SSE streaming responses.
- Profiles with ordered fallback chains, per-target timeouts and a profile deadline.
- Circuit breaker per target (`provider/model`) with generation-checked admission tickets.
- Provider adapters: `openai_compat`, `anthropic`, `mock`.
- `GET /v1/models`, `/healthz`, `/readyz`, `/metrics`.
- Bearer-token auth with hashed tokens, per-token profile permissions and rate limits.
- Unified error format, request IDs, JSON logs, Prometheus metrics.
- OpenAPI snapshot, tests with the mock provider and respx.
- Dockerfile, compose stack with Ollama and optional Prometheus/Grafana, GitHub Actions CI
  with pip-audit and Trivy.
- `scripts/hash_token.py` and `scripts/smoke.py`.
- Error classes `not_found` (404), `too_large` (413) and `local_overload` (local pool timeout):
  they fall back without counting towards the circuit breaker.
- Startup validation of token entries (unknown profiles, duplicate names or hashes), provider
  `base_url` and profile names.

### Fixed

- Streaming fallback no longer stops at a role-only first chunk; an error or stall before the
  first content still falls back.
- A timeout caused by the profile deadline is recorded as `deadline` (504) and no longer trips the
  circuit of the fallback target.
- Malformed Anthropic stream events, and unexpected errors during a stream, end the stream with
  `event: error` and `[DONE]` instead of cutting it off.
- Late results of requests admitted before a circuit state change can no longer release the
  half-open probe or close the circuit.
- `gateway_fallbacks_total` no longer counts skipped targets or a fallback after the last target.
- `/v1/models` no longer shows providers and circuits outside a restricted token's profiles.
- All chunks of one stream share the same `id` and `created`.
