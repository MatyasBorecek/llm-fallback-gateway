"""Bearer token authentication against SHA-256 hashes from the environment.

`GATEWAY_API_KEYS` holds entries separated by `;`:

    <name>:<sha256 hex of the token>:<rate limit name>:<allowed profiles separated by |>

The profile list may be `*`, which also allows direct `provider/model` requests.
Plain tokens are never stored; `scripts/hash_token.py` generates a token and its entry.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass

from llm_gateway.config import ConfigError

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class AuthConfigError(ConfigError, ValueError):
    """GATEWAY_API_KEYS cannot be parsed."""


@dataclass(frozen=True, slots=True)
class TokenEntry:
    name: str
    sha256: str
    rate_limit: str
    profiles: frozenset[str]

    @property
    def allows_direct(self) -> bool:
        return "*" in self.profiles

    def allows_profile(self, profile: str) -> bool:
        return "*" in self.profiles or profile in self.profiles


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def parse_api_keys(raw: str) -> list[TokenEntry]:
    entries: list[TokenEntry] = []
    names: set[str] = set()
    digests: dict[str, str] = {}
    for chunk in raw.split(";"):
        part = chunk.strip()
        if not part:
            continue
        fields = part.split(":")
        if len(fields) != 4:
            raise AuthConfigError(
                "each entry must be '<name>:<sha256>:<rate limit>:<profiles>' "
                f"(entry #{len(entries) + 1} has {len(fields)} fields)"
            )
        name, digest, limit, profiles = (f.strip() for f in fields)
        digest = digest.lower()
        if not name or name in names:
            raise AuthConfigError(f"token name {name!r} is empty or duplicated")
        if not _HEX64.match(digest):
            raise AuthConfigError(f"token {name!r}: hash must be 64 hex characters")
        if digest in digests:
            raise AuthConfigError(
                f"tokens {digests[digest]!r} and {name!r} have the same hash; "
                "each token needs its own"
            )
        allowed = frozenset(p.strip() for p in profiles.split("|") if p.strip())
        if not limit or not allowed:
            raise AuthConfigError(f"token {name!r}: rate limit and profiles must not be empty")
        names.add(name)
        digests[digest] = name
        entries.append(TokenEntry(name, digest, limit, allowed))
    return entries


class Authenticator:
    def __init__(self, entries: list[TokenEntry]) -> None:
        self._entries = entries

    @property
    def configured(self) -> bool:
        return bool(self._entries)

    def lookup(self, token: str) -> TokenEntry | None:
        """Compare the token's hash with every entry in constant time per entry."""
        digest = hash_token(token)
        found: TokenEntry | None = None
        for entry in self._entries:
            if hmac.compare_digest(digest, entry.sha256):
                found = entry
        return found
