"""Smoke test against a running gateway with real provider keys.

Calls every enabled provider model directly (`<provider>/<model>`), once without and once
with streaming, and prints Markdown table rows for docs/providers-verification.md.

Usage:
    GATEWAY_URL=http://localhost:8000 GATEWAY_TOKEN=<token with *> python scripts/smoke.py

Only the gateway token is read; provider keys stay in the gateway's environment and are
never printed. Exit code 1 if any call failed.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import UTC, datetime

import httpx

PROMPT = "Reply with one short sentence: what is the capital of France?"


def _post(client: httpx.Client, model: str, stream: bool) -> tuple[str, str, str]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 40,
        "stream": stream,
    }
    start = time.perf_counter()
    if not stream:
        r = client.post("/v1/chat/completions", json=body)
        ms = f"{(time.perf_counter() - start) * 1000:.0f}"
        if r.status_code != 200:
            return f"HTTP {r.status_code}", ms, r.json().get("error", {}).get("type", "")
        return "ok", ms, r.json()["choices"][0]["message"]["content"]
    text: list[str] = []
    first_ms = ""
    error = ""
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        if r.status_code != 200:
            r.read()
            ms = f"{(time.perf_counter() - start) * 1000:.0f}"
            return f"HTTP {r.status_code}", ms, r.json().get("error", {}).get("type", "")
        event = "message"
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if event == "error":
                    error = obj["error"]["message"]
                    continue
                if not first_ms:
                    first_ms = f"{(time.perf_counter() - start) * 1000:.0f}"
                for choice in obj.get("choices", []):
                    text.append(choice.get("delta", {}).get("content") or "")
            elif not line:
                event = "message"
    if error:
        return "stream error", first_ms, error
    return "ok", f"{first_ms} (first chunk)", "".join(text)


def main() -> int:
    url = os.environ.get("GATEWAY_URL", "http://localhost:8000")
    token = os.environ.get("GATEWAY_TOKEN")
    if not token:
        print("set GATEWAY_TOKEN to a gateway token with '*' permission", file=sys.stderr)
        return 2
    headers = {"Authorization": f"Bearer {token}"}
    with httpx.Client(base_url=url, headers=headers, timeout=60) as client:
        models = client.get("/v1/models")
        models.raise_for_status()
        targets = [
            m["id"]
            for m in models.json()["data"]
            if m["kind"] == "target" and not m["id"].startswith("mock/")
        ]
        if not targets:
            print("no enabled non-mock provider; set the provider keys", file=sys.stderr)
            return 1
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        print("| Date | Target | Mode | Result | Latency ms | Reply (first 60 chars) |")
        print("|---|---|---|---|---|---|")
        failed = False
        for target in targets:
            for stream in (False, True):
                result, ms, reply = _post(client, target, stream)
                failed |= result != "ok"
                reply = " ".join(reply.split())[:60].replace("|", "/")
                mode = "stream" if stream else "json"
                print(f"| {stamp} | {target} | {mode} | {result} | {ms} | {reply} |")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
