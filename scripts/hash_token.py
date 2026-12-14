"""Generate a client token and its GATEWAY_API_KEYS entry.

Usage: python scripts/hash_token.py <name> [rate_limit] [profiles]

The token is printed once to stdout; only its SHA-256 hash goes into GATEWAY_API_KEYS.
`profiles` is `*` (all profiles and direct targets) or a `|`-separated list.
"""

from __future__ import annotations

import hashlib
import secrets
import sys


def main(argv: list[str]) -> int:
    if not 1 <= len(argv) <= 3:
        print(__doc__, file=sys.stderr)
        return 2
    name = argv[0]
    rate_limit = argv[1] if len(argv) > 1 else "default"
    profiles = argv[2] if len(argv) > 2 else "*"
    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    print(f"token (give to the client, store it nowhere else): {token}")
    print(f"GATEWAY_API_KEYS entry: {name}:{digest}:{rate_limit}:{profiles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
