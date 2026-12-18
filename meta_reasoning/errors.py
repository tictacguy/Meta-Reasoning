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
    """

