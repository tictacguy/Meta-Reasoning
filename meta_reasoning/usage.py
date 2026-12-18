"""Token usage reported by backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TokenUsage:
    """Tokens used by one or more model calls."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(self.input_tokens + other.input_tokens,
                          self.output_tokens + other.output_tokens)

    @classmethod
    def from_response(cls, raw: dict[str, Any] | None) -> TokenUsage:
        """Read usage from a backend response.

        Backends may report it as ``{"usage": {"input_tokens": .., "output_tokens": ..}}`` or in
        the OpenAI form ``{"usage": {"prompt_tokens": .., "completion_tokens": ..}}``. A response
        without usage counts as zero.
        """
        usage = (raw or {}).get("usage")
        if not isinstance(usage, dict):
            return cls()

        def _int(*keys: str) -> int:
            for k in keys:
                v = usage.get(k)
                if isinstance(v, (int, float)) and v >= 0:
                    return int(v)
            return 0

        return cls(_int("input_tokens", "prompt_tokens"), _int("output_tokens", "completion_tokens"))
