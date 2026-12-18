"""
Generative Substrate (Level 1): the LLM interface.

The model is stateless by design. It does not decide objectives, strategies,
or validity. It is a linguistic machine, not a mind.
This module handles prompt construction and structured output parsing.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol

from pydantic import ValidationError

from .errors import BackendError
from .types import (
    CognitiveMove,
    Mutation,
    ParseStatus,
    ProtocolOutput,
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
        if not isinstance(text, str):
            text = json.dumps(text, default=str) if isinstance(text, (dict, list)) else str(text)
        data, exact = _find_protocol_object(text)
        if data is None:
            # No protocol object: keep the raw text as unstructured output.
            return StructuredOutput(content=text, reasoning_trace=_default_trace(), raw=raw,
                                    parse_status="unstructured")
        status: ParseStatus = "parsed" if exact and _matches_protocol(data) else "repaired"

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
            content = json.dumps(content, default=str)
        return StructuredOutput(content=content, reasoning_trace=parsed_trace, raw=raw,
                                parse_status=status)


_FENCE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)
_MAX_SCAN = 64  # start positions tried when looking for an object inside other text
_PROTOCOL_KEYS = ("content", "reasoning_trace")


def _find_protocol_object(text: str) -> tuple[dict[str, Any] | None, bool]:
    """Find the protocol JSON object in the model output.

    Returns the object and whether it was the whole text. Models often wrap the object in a code
    fence or add a sentence before or after it; an object found that way counts only if it has
    one of the protocol keys, so stray JSON in prose is not mistaken for the answer.
    """
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        return data, True
    if data is not None:
        return None, False  # valid JSON, but not an object

    def usable(obj: Any) -> bool:
        return isinstance(obj, dict) and any(k in obj for k in _PROTOCOL_KEYS)

    for block in _FENCE.findall(text):
        try:
            obj = json.loads(block)
        except ValueError:
            continue
        if usable(obj):
            return obj, False

    decoder = json.JSONDecoder()
    start = text.find("{")
    tries = 0
    while start != -1 and tries < _MAX_SCAN:
        tries += 1
        try:
            obj, _ = decoder.raw_decode(text, start)
        except ValueError:
            obj = None
        if usable(obj):
            return obj, False
        start = text.find("{", start + 1)
    return None, False


def _matches_protocol(data: dict[str, Any]) -> bool:
    """True when the object validates against the protocol schema as it is."""
    try:
        out = ProtocolOutput.model_validate(data)
    except ValidationError:
        return False
    return bool(out.reasoning_trace.moves)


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
