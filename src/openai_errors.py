"""Tell OpenAI's different HTTP 429s apart.

OpenAI answers both "too many requests" and "your account has no credits" with
HTTP 429. Only the first is cured by waiting; the second fails identically on
every retry until someone adds credits. Treating them the same produced the
misleading "rate limiting requests, try again shortly" message.
"""

from __future__ import annotations

from enum import Enum

_QUOTA_CODES = frozenset({"insufficient_quota", "credit_balance_exhausted", "billing_hard_limit_reached"})


class Failure(Enum):
    QUOTA = "quota"
    RATE_LIMIT = "rate_limit"
    AUTH = "auth"
    NETWORK = "network"
    OTHER = "other"


def classify(exc: Exception) -> tuple[Failure, float | None]:
    """Return what kind of failure this is, plus Retry-After seconds if given."""
    status = getattr(exc, "status_code", None)
    code = str(getattr(exc, "code", "") or "")
    body = getattr(exc, "body", None)
    error_type = str(body.get("type", "")) if isinstance(body, dict) else ""

    if code in _QUOTA_CODES or error_type in _QUOTA_CODES:
        return Failure.QUOTA, None
    if status == 429:
        return Failure.RATE_LIMIT, _retry_after(exc)
    if status in (401, 403):
        return Failure.AUTH, None

    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "connection" in name or "timeout" in name or "connect" in text or "timed out" in text:
        return Failure.NETWORK, None
    return Failure.OTHER, None


def _retry_after(exc: Exception) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    raw = headers.get("retry-after") if hasattr(headers, "get") else None
    try:
        return max(0.0, float(raw)) if raw is not None else None
    except (TypeError, ValueError):
        return None
