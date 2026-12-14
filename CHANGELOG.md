# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12

### Added

- OpenAI-compatible `POST /v1/chat/completions` with JSON and SSE streaming responses.
- Profiles with ordered fallback chains, per-target timeouts and a profile deadline.
- Per-provider circuit breaker.
- Provider adapters: `openai_compat`, `anthropic`, `mock`.
- `GET /v1/models`, `/healthz`, `/readyz`, `/metrics`.
- Bearer-token auth with hashed tokens, per-token profile permissions and rate limits.
- Unified error format, request IDs, JSON logs, Prometheus metrics.
- OpenAPI snapshot, tests with the mock provider and respx.
- Dockerfile, compose stack with Ollama and optional Prometheus/Grafana, GitHub Actions CI
  with pip-audit and Trivy.
- `scripts/hash_token.py` and `scripts/smoke.py`.
