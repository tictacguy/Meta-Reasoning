"""Exceptions raised by meta_reasoning.

Failures during a run derive from MetaReasoningError, so callers can catch library
failures without catching unrelated bugs. Invalid arguments raise ValueError or TypeError.
"""

from __future__ import annotations


class MetaReasoningError(Exception):
    """Base class for errors raised by meta_reasoning."""


class BackendError(MetaReasoningError):
    """The LLM backend failed or returned something that is not a response.

    The original exception, when there is one, is available as ``__cause__``.
    ``retryable`` is True when trying again may succeed (timeouts, rate limits, 5xx).
    """

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class MCPToolError(MetaReasoningError):
    """An MCP tool failed, asked for input, or was called after its server was closed."""
