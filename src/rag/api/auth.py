"""API-key authentication. The tenant is derived from the key, never from the request body."""

from __future__ import annotations

import hmac
from collections.abc import Awaitable, Callable

from fastapi import Header, HTTPException, status

from rag.config import Settings


def make_auth_dependency(settings: Settings) -> Callable[..., Awaitable[str]]:
    keys = settings.api_keys
    if not keys and settings.environment != "dev":
        # Settings validation already refuses this in prod; keep the guard for test/staging.
        raise RuntimeError("API keys must be configured outside dev")

    async def authenticate(x_api_key: str | None = Header(default=None)) -> str:
        if not keys:
            return "default"  # dev only: auth disabled explicitly
        if x_api_key:
            for known_key, tenant in keys.items():
                if hmac.compare_digest(x_api_key.encode(), known_key.encode()):
                    return tenant
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return authenticate
