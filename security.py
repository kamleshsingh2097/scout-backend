"""
Portal isolation & authentication gates.
Phase 1: Validates portal_id allowlist + per-portal X-Portal-Key header.
Phase 2: Swap verify_portal_access() to validate Liferay OAuth2/JWT claims.
"""

from __future__ import annotations

import hmac
from fastapi import Header, HTTPException, status

from config import ALLOWED_PORTALS, settings
from logger_config import get_logger

logger = get_logger(__name__)


def verify_portal_access(
    portal_id: str,
    portal_key: str | None,
) -> str:
    """
    Enforce that `portal_id` is in the allowlist and `portal_key` matches
    the exact secret configured for that portal.
    """
    normalized_portal = (portal_id or "").strip().lower()
    if normalized_portal not in ALLOWED_PORTALS:
        logger.warning("Rejected invalid portal_id='%s'", portal_id)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid portal_id '{portal_id}'. Allowed: {list(ALLOWED_PORTALS)}",
        )

    expected_key = settings.PORTAL_KEYS.get(normalized_portal, "")
    if not expected_key:
        logger.error("Server misconfiguration: PORTAL_KEY not set for portal '%s'", normalized_portal)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Portal authentication is not configured on the server.",
        )

    if not portal_key or not hmac.compare_digest(portal_key, expected_key):
        logger.warning("Unauthorized access attempt to portal '%s'", normalized_portal)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing X-Portal-Key for the requested portal.",
        )

    return normalized_portal


def verify_sync_key(
    x_sync_key: str | None = Header(default=None, alias="X-Sync-Key"),
) -> None:
    """FastAPI dependency protecting POST /api/v1/sync."""
    expected_key = settings.SYNC_ADMIN_KEY
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="SYNC_ADMIN_KEY is not configured on the server.",
        )
    if not x_sync_key or not hmac.compare_digest(x_sync_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing X-Sync-Key.",
        )