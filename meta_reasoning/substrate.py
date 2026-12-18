"""
Generative Substrate (Level 1): the LLM interface.

The model is stateless by design. It does not decide objectives, strategies,
or validity. It is a linguistic machine, not a mind.
This module handles prompt construction and structured output parsing.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol

from .errors import BackendError
from .types import (
    CognitiveMove,
    Mutation,
    ReasoningTrace,
    StructuredOutput,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt that enforces the structured output protocol
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a generative substrate. You produce structured reasoning output.

EVERY response MUST be valid JSON with this exact schema:
{
  "content": "<your answer>",
  "reasoning_trace": {
    "moves": ["<move1>", "<move2>", ...],
    "depth": <integer>,
    "confidence_markers": <integer>,
    "abstraction_level": "<low|medium|high>"
  }
}

Valid moves: assumption, deduction, induction, abduction, analogy, contradiction, enumeration, compression, narrative_simulation.

You MUST classify every reasoning step you take using these moves.
Do NOT add any text outside the JSON object."""


class LLMBackend(Protocol):
    """Protocol for any LLM backend (OpenAI, Anthropic, local, mock)."""
    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]: ...


class Substrate:
    """Wraps an LLM backend, enforcing structured output and cognitive constraints."""

    def __init__(self, backend: LLMBackend) -> None:
        self._backend = backend

    def generate(
        self,
        task: str,
        mutations: list[Mutation] | None = None,
        history_summary: str | None = None,
    ) -> StructuredOutput:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        if history_summary:
            messages.append({
                "role": "system",
                "content": f"Cognitive history (avoid repeating these patterns):\n{history_summary}",
            })

        constraint_block = self._build_constraints(mutations or [])
        user_content = f"{constraint_block}\n\nTask: {task}" if constraint_block else f"Task: {task}"
        messages.append({"role": "user", "content": user_content})

        try:
            raw = self._backend.generate(messages)
        except BackendError:
            raise
        except Exception as e:
            raise BackendError(f"backend {type(self._backend).__name__} failed: {e}") from e
        if not isinstance(raw, dict):
            raise BackendError(
                f"backend {type(self._backend).__name__} returned {type(raw).__name__}, expected a dict"
            )
        return self._parse(raw)

    @staticmethod
    def _build_constraints(mutations: list[Mutation]) -> str:
        if not mutations:
            return ""
        lines = ["COGNITIVE CONSTRAINTS (you MUST obey these):"]
        for i, m in enumerate(mutations, 1):
            lines.append(f"  {i}. {m.to_prompt_constraint()}")
        return "\n".join(lines)

    @staticmethod
    def _parse(raw: dict[str, Any]) -> StructuredOutput:
        text = raw.get("content", "") or raw.get("text", "") or ""
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict):
            # Not a JSON object: keep the raw text as unstructured output.
            return StructuredOutput(content=text, reasoning_trace=_default_trace(), raw=raw)

        trace = data.get("reasoning_trace")
        if not isinstance(trace, dict):
            logger.warning(
                "reasoning_trace is missing or not a JSON object (got %s); using a default trace",
                type(trace).__name__,
            )
            trace = {}

        moves_raw = trace.get("moves", [])
        if not isinstance(moves_raw, list):
            moves_raw = []
        valid_moves: list[CognitiveMove] = []
        unknown: list[Any] = []
        for m in moves_raw:
            try:
                valid_moves.append(CognitiveMove(m))
            except (ValueError, TypeError):
                unknown.append(m)
        if unknown:
            logger.warning("Ignoring reasoning moves outside the taxonomy: %s", unknown)

        parsed_trace = ReasoningTrace(
            moves=valid_moves or [CognitiveMove.ASSUMPTION],
            depth=_non_negative_int(trace.get("depth"), default=1),
            confidence_markers=_non_negative_int(trace.get("confidence_markers"), default=0),
            abstraction_level=str(trace.get("abstraction_level", "low")),
        )
        content = data.get("content", text)
        if not isinstance(content, str):
            content = json.dumps(content)
        return StructuredOutput(content=content, reasoning_trace=parsed_trace, raw=raw)


def _default_trace() -> ReasoningTrace:
    return ReasoningTrace(
        moves=[CognitiveMove.ASSUMPTION], depth=1, confidence_markers=0, abstraction_level="low"
    )


def _non_negative_int(value: Any, default: int) -> int:
    """Models sometimes write numbers as strings or words; anything unusable falls back."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return n if n >= 0 else default
