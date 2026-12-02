"""API-key check. Keys come from GATEWAY_API_KEYS. When none are set, auth is off (dev only)."""

import hmac

from fastapi import Header, HTTPException, Request

from app.config import Settings


def _extract_key(x_api_key: str | None, authorization: str | None) -> str | None:
    if x_api_key:
        return x_api_key.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def make_auth_dependency(settings: Settings):
    """Returns a FastAPI dependency that yields a client identifier for rate limiting and logs."""
    valid_keys = sorted(settings.api_keys)

    async def require_api_key(
        request: Request,
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> str:
        if not valid_keys:
            return f"ip:{request.client.host if request.client else 'unknown'}"
        presented = _extract_key(x_api_key, authorization)
        if presented is None:
            raise HTTPException(status_code=401, detail="missing API key")
        # Compare against every key so the loop does not stop at the first match.
        matched: str | None = None
        for key in valid_keys:
            if hmac.compare_digest(presented.encode(), key.encode()):
                matched = key
        if matched is None:
            raise HTTPException(status_code=401, detail="invalid API key")
        return f"key:{matched}"

    return require_api_key
