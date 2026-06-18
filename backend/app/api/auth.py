"""Optional bearer-token auth.

Single-user local demo by default (``SAFEAIR_AUTH_ENABLED=false``), so the dependency is a no-op. When
enabled, every protected route requires ``Authorization: Bearer <SAFEAIR_AUTH_TOKEN>``. The toggle lives
in code (not removed) so multi-user deployment is a config change, not a rewrite.
"""

from __future__ import annotations

from fastapi import Header, HTTPException, status

from app.config import get_settings


def require_auth(authorization: str | None = Header(default=None)) -> None:
    """FastAPI dependency enforcing the token only when auth is enabled."""
    settings = get_settings()
    if not settings.auth_enabled:
        return
    expected = f"Bearer {settings.auth_token}"
    if not settings.auth_token or authorization != expected:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid or missing token")
