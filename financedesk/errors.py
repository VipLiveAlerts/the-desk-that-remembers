"""Error hierarchy for the desk.

Every failure mode is a DeskError subclass so callers can distinguish
"the backend hiccuped, retry" from "you handed me garbage, fix your input"
from "the market feed is down, fall back to fixtures".
"""

from __future__ import annotations


class DeskError(Exception):
    """Base class for every error the desk raises on purpose."""


class ValidationError(DeskError):
    """Caller supplied invalid input (empty memory, unknown kind, bad limit)."""


class MemoryBackendError(DeskError):
    """The shared-memory backend failed.

    ``retryable`` tells the caller whether trying again could plausibly
    succeed (timeouts, 429s, 5xx) or not (auth, malformed request).
    """

    def __init__(self, message: str, *, retryable: bool = False,
                 status: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class MekoError(MemoryBackendError):
    """Meko Cloud (MCP or REST) returned an error or an unusable payload."""


class DataSourceError(DeskError):
    """A market-data source failed; callers fall back to bundled fixtures."""
