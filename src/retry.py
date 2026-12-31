"""Shared exponential-backoff retry utilities for rate-limited API calls (HTTP 429 / 5xx)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TypeVar

from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from src.config import get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T")


def is_daily_quota_exhausted(exc: BaseException) -> bool:
    """Return True if the error indicates a daily RPD quota limit (cannot succeed on retry)."""
    msg = str(exc).lower()
    return "requestsperday" in msg or "per day limit" in msg


def is_transient_api_error(exc: BaseException) -> bool:
    """Return True for transient HTTP 429 RPM limits and 5xx/network errors."""
    if is_daily_quota_exhausted(exc):
        return False

    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status, int) and status in {429, 500, 502, 503, 504}:
        return True

    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "429",
            "rate limit",
            "too many requests",
            "resource_exhausted",
            "quota",
            "temporarily unavailable",
            "timed out",
        )
    )


def call_with_retry(
    fn: Callable[[], T],
    *,
    operation: str = "api_call",
    max_retries: int | None = None,
    max_wait_seconds: float = 8.0,
) -> T:
    """Execute `fn` with exponential backoff + jitter on HTTP 429 / transient errors."""
    settings = get_settings()
    retries = settings.max_retries if max_retries is None else max(0, max_retries)
    attempts = retries + 1

    retrying = retry(
        reraise=True,
        stop=stop_after_attempt(attempts),
        wait=wait_exponential_jitter(
            initial=settings.retry_base_delay_seconds,
            max=max_wait_seconds,
        ),
        retry=retry_if_exception(is_transient_api_error),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    logger.debug("Running %s with max %d attempts", operation, attempts)
    return retrying(fn)()
