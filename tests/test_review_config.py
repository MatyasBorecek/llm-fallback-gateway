"""Review fixes: /v1/models visibility for restricted tokens and startup validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from llm_gateway.auth import hash_token
from llm_gateway.config import ConfigError, Settings, load_config, parse_config
from llm_gateway.main import create_app
from tests.conftest import (
    ADMIN_TOKEN,
    LIMITED_TOKEN,
    ClientFactory,
    api_keys,
    auth,
    base_config,
    mock,
)

ROOT = Path(__file__).resolve().parent.parent


async def _start(config: dict[str, Any], keys: str) -> None:
    settings = Settings(api_keys=keys, log_level="WARNING")
    app = create_app(settings, parse_config(config), env={})
    async with app.router.lifespan_context(app):
        pass


# -- R7: /v1/models visibility -----------------------------------------------------------


async def test_models_restricted_token_sees_only_its_chains(make_client: ClientFactory) -> None:
    cfg = base_config(providers={"off": mock(models=["x1"]), "other": mock(models=["y1", "y2"])})
    async with make_client(cfg) as c:
        # touch circuits for every target so they all exist in the registry
        for model in ("profile:fallback", "other/y1"):
            await c.post(
                "/v1/chat/completions",
                json={"model": model, "messages": [{"role": "user", "content": "hi"}]},
                headers=auth(),
            )
        limited = (await c.get("/v1/models", headers=auth(LIMITED_TOKEN))).json()
        admin = (await c.get("/v1/models", headers=auth(ADMIN_TOKEN))).json()
    assert [p["name"] for p in limited["profiles"]] == ["fast"]
    assert [p["name"] for p in limited["providers"]] == ["good"]
    assert limited["providers"][0]["models"] == ["m1"]
    assert {t["target"] for t in limited["circuits"]} <= {"good/m1"}
    assert [d["id"] for d in limited["data"]] == ["profile:fast"]
    assert {p["name"] for p in admin["providers"]} == {"good", "bad", "off", "other"}
    assert {t["target"] for t in admin["circuits"]} >= {"bad/m1", "good/m1", "other/y1"}


async def test_models_restricted_token_hides_disabled_provider(make_client: ClientFactory) -> None:
    cfg = base_config(
        providers={
            "cloud": {
                "type": "openai_compat",
                "base_url": "https://example.invalid/v1",
                "api_key_env": "NOPE_KEY",
                "models": ["c1"],
            }
        }
    )
    async with make_client(cfg) as c:
        limited = (await c.get("/v1/models", headers=auth(LIMITED_TOKEN))).json()
        admin = (await c.get("/v1/models", headers=auth(ADMIN_TOKEN))).json()
    assert "cloud" not in {p["name"] for p in limited["providers"]}
    assert "cloud" in {p["name"] for p in admin["providers"]}


# -- R8: startup validation --------------------------------------------------------------

D1 = hash_token("one")
D2 = hash_token("two")


@pytest.mark.parametrize(
    ("keys", "match"),
    [
        (f"a:{D1}:default:nope", "unknown profile"),
        (f"a:{D1}:default:fast|nope", "unknown profile"),
        (f"a:{D1}:default:fast;b:{D1}:default:fast", "same hash"),
        (f"a:{D1}:default:fast;a:{D2}:default:fast", "duplicated"),
    ],
)
async def test_bad_api_keys_fail_startup(keys: str, match: str) -> None:
    with pytest.raises(ConfigError, match=match) as exc:
        await _start(base_config(), keys)
    assert D1 not in str(exc.value)
    assert D2 not in str(exc.value)


async def test_valid_keys_start() -> None:
    await _start(base_config(), f"a:{D1}:default:fast|fallback;b:{D2}:default:*")
    await _start(base_config(), api_keys())


def _with_url(url: str) -> dict[str, Any]:
    return base_config(providers={"x": {"type": "openai_compat", "base_url": url, "models": ["m"]}})


@pytest.mark.parametrize(
    "url", ["", "localhost:8000/v1", "ftp://host/v1", "http://", "https:///v1", "api.example.com"]
)
def test_bad_base_url_rejected(url: str) -> None:
    with pytest.raises(ConfigError, match="base_url"):
        parse_config(_with_url(url))


def test_bad_anthropic_base_url_rejected() -> None:
    cfg = base_config(providers={"a": {"type": "anthropic", "base_url": "nohost", "models": ["m"]}})
    with pytest.raises(ConfigError, match="base_url"):
        parse_config(cfg)


@pytest.mark.parametrize("url", ["http://localhost:8000/v1", "https://api.example.com"])
def test_good_base_url_accepted(url: str) -> None:
    parse_config(_with_url(url))


@pytest.mark.parametrize("name", ["a|b", "a;b", "a:b", "a b", " ", "", "a\tb"])
def test_ungrantable_profile_names_rejected(name: str) -> None:
    profile = {"chain": [{"target": "good/m1", "timeout_s": 2}]}
    cfg = base_config(profiles={name: profile})
    with pytest.raises(ConfigError, match="profile name"):
        parse_config(cfg)


@pytest.mark.parametrize("name", ["fast", "local-first", "a.b_c", "x/y"])
def test_grantable_profile_names_accepted(name: str) -> None:
    profile = {"chain": [{"target": "good/m1", "timeout_s": 2}]}
    parse_config(base_config(profiles={name: profile}))


@pytest.mark.parametrize("name", ["config/gateway.example.yaml", "config/gateway.loadtest.yaml"])
def test_shipped_configs_load(name: str) -> None:
    load_config(ROOT / name)
