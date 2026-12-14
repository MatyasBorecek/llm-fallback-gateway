# Provider verification

Tests in `tests/` never call real providers: the adapters are tested against simulated
responses (respx) and the mock provider. This file records manual runs of
`scripts/smoke.py` against the real APIs.

## How to run

1. Copy `.env.example` to `.env` and set `GATEWAY_API_KEYS`, `MISTRAL_API_KEY` and
   `ANTHROPIC_API_KEY`.
2. `docker compose up -d` (starts the gateway, Ollama and pulls the local model).
3. `GATEWAY_URL=http://localhost:8000 GATEWAY_TOKEN=<token> uv run python scripts/smoke.py`
4. Paste the printed rows below together with the gateway version and commit.

## Results

Not yet run.
