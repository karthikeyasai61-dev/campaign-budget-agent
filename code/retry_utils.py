"""Shared retry/backoff helper for transient Gemini API and rate-limit errors."""

from __future__ import annotations

import random
import re
import time
from typing import Callable, TypeVar

T = TypeVar("T")

RETRYABLE_MARKERS = (
    "429",
    "503",
    "500",
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
    "TOO_MANY_REQUESTS",
    "DEADLINE_EXCEEDED",
    "TIMEOUT",
    "CONNECTION",
    "CONNECTERROR",
    "GETADDRINFO",
    "REMOTEPROTOCOLERROR",
    "DISCONNECTED",
)


def is_retryable_error(exc: Exception) -> bool:
    """Return True if the exception looks like a transient rate-limit or server error."""
    msg = f"{type(exc).__name__}: {exc}".upper()
    if "PERDAY" in msg or "REQUESTS PER DAY" in msg:
        return False
    return any(marker in msg for marker in RETRYABLE_MARKERS)


def call_with_backoff(
    fn: Callable[[], T],
    max_attempts: int = 5,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
) -> T:
    """Execute fn() with jittered exponential backoff on transient API errors."""
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            if attempt == max_attempts - 1 or not is_retryable_error(exc):
                raise
            delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0.0, 1.0)
            m = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
            if m:
                delay = min(65.0, float(m.group(1)) + 2.0)
            time.sleep(delay)
    raise RuntimeError("Unreachable backoff state")
