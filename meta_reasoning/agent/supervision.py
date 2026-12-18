"""When an agent should continue, retry, finish, stop or ask for help.

The supervisor reviews each step of an agent loop and returns a decision. It looks only at what
can be observed from outside the model: which tools were called with which arguments, whether
they worked, whether the step proposed an answer, and how many tokens and seconds were spent.
It does not use labels the model gives to its own reasoning.

Rules, checked in this order after every step:

1. An answer is accepted (``FINISH``), unless the policy requires a tool that has not been used
   successfully yet; then the agent is asked to use it first.
2. Consecutive steps in which every tool call failed: past the limit, ``ESCALATE``.
3. The same tool called again with the same arguments, past the limit: the agent is told to
   use the result it has or try something else.
4. A step with no tool call and no answer: ``RETRY`` with an instruction to do one or the
   other. Past the limit, ``ESCALATE``.

Otherwise the decision is ``CONTINUE``. A corrective instruction is given at most
``max_corrections`` times for the same reason; after that the supervisor escalates.

Limits come last and win over every decision except ``FINISH``: when the step limit, the token
budget or the time limit is reached, the decision is ``STOP``, so no rule can extend a run past
its budget.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..usage import TokenUsage


class Action(str, Enum):
    """What the agent loop should do next."""

    CONTINUE = "continue"   # run the next step, adding the decision's instructions if any
    RETRY = "retry"         # run the step again, with the decision's instructions
    FINISH = "finish"       # accept the proposed answer
    STOP = "stop"           # end the run without an accepted answer
    ESCALATE = "escalate"   # ask a person or a stronger model for help, or stop


@dataclass(frozen=True)
class ToolCall:
    """A tool call requested by the model."""

    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)

    def key(self) -> tuple[str, str]:
        """Identity of the call: tool name and arguments in canonical JSON."""
        return self.name, json.dumps(self.arguments, sort_keys=True, default=str)


@dataclass(frozen=True)
class ToolResult:
    """The outcome of one tool call."""

    call: ToolCall
    ok: bool
    output: str = ""


@dataclass(frozen=True)
class Step:
    """One step of an agent: a model turn and the tool calls it made, if any.

    ``answer`` is the final answer the model proposed in this step, or None. ``duration_s`` is
    the time spent on the step (model call and tools), or 0 when unknown.
    """

    tool_results: tuple[ToolResult, ...] = ()
    answer: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    duration_s: float = 0.0


@dataclass(frozen=True)
class Decision:
    """The supervisor's decision after a step.

    ``reason`` is a stable code (for example ``"repeated_call"``) for logs, traces and tests;
    ``message`` explains it in words. ``instructions`` are sentences to add to the next prompt.
    """

    action: Action
    reason: str
    message: str = ""
    instructions: tuple[str, ...] = ()


@dataclass(frozen=True)
class SupervisionPolicy:
    """Limits and rules for one agent run. ``None`` disables a limit."""

    max_steps: int = 20
    max_tokens: int | None = None
    max_seconds: float | None = None
    max_identical_calls: int = 2
    max_consecutive_tool_errors: int = 3
    max_empty_steps: int = 2
    max_corrections: int = 1
    answer_requires_tools: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("max_steps", "max_identical_calls", "max_consecutive_tool_errors",
                     "max_empty_steps"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.max_corrections < 0:
            raise ValueError("max_corrections must not be negative")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if self.max_seconds is not None and self.max_seconds <= 0:
            raise ValueError("max_seconds must be positive")


class Supervisor:
    """Reviews the steps of one agent run. Create a new one for each run."""

    def __init__(self, policy: SupervisionPolicy | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.policy = policy or SupervisionPolicy()
        self._clock = clock
        self._started = clock()
        self._steps = 0
        self._usage = TokenUsage()
        self._calls: Counter[tuple[str, str]] = Counter()
        self._tools_ok: set[str] = set()
        self._error_streak = 0
        self._empty_streak = 0
        self._corrections: Counter[str] = Counter()
        self.decisions: list[Decision] = []

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def usage(self) -> TokenUsage:
        return self._usage

    def review(self, step: Step) -> Decision:
        """Record a step and decide what the loop should do next."""
        decision = self._decide(step)
        if decision.action is not Action.FINISH:
            decision = self._limit_reached() or decision
        self.decisions.append(decision)
        return decision

    def _limit_reached(self) -> Decision | None:
        p = self.policy
        if p.max_tokens is not None and self._usage.total_tokens >= p.max_tokens:
            return Decision(Action.STOP, "token_budget",
                            f"{self._usage.total_tokens} tokens used, budget {p.max_tokens}.")
        elapsed = self._clock() - self._started
        if p.max_seconds is not None and elapsed >= p.max_seconds:
            return Decision(Action.STOP, "time_limit",
                            f"{elapsed:.1f} s elapsed, limit {p.max_seconds:g} s.")
        if self._steps >= p.max_steps:
            return Decision(Action.STOP, "step_limit", f"Reached {p.max_steps} steps.")
        return None

    def _decide(self, step: Step) -> Decision:
        p = self.policy
        self._steps += 1
        self._usage = self._usage + step.usage
        for r in step.tool_results:
            self._calls[r.call.key()] += 1
            if r.ok:
                self._tools_ok.add(r.call.name)
        if step.tool_results and not any(r.ok for r in step.tool_results):
            self._error_streak += 1
        elif step.tool_results:
            self._error_streak = 0
        empty = not step.tool_results and step.answer is None
        self._empty_streak = self._empty_streak + 1 if empty else 0

        if step.answer is not None:
            if p.answer_requires_tools and not (p.answer_requires_tools & self._tools_ok):
                tools = ", ".join(sorted(p.answer_requires_tools))
                return self._correct(
                    "answer_without_required_tool",
                    f"Before giving a final answer, use one of these tools: {tools}.")
            return Decision(Action.FINISH, "answered", "The agent proposed an answer.")

        if self._error_streak >= p.max_consecutive_tool_errors:
            return Decision(Action.ESCALATE, "tool_errors",
                            f"Every tool call failed in the last {self._error_streak} steps.")

        repeated = sorted({r.call.name for r in step.tool_results
                           if self._calls[r.call.key()] > p.max_identical_calls})
        if repeated:
            return self._correct(
                "repeated_call",
                f"You already called {', '.join(repeated)} with the same arguments "
                f"{p.max_identical_calls} times. Use the result you have, change the "
                "arguments, or give your final answer.")

        if empty:
            if self._empty_streak >= p.max_empty_steps:
                return Decision(Action.ESCALATE, "no_progress",
                                f"{self._empty_streak} steps in a row without a tool call "
                                "or an answer.")
            return Decision(Action.RETRY, "empty_step", "The step had no tool call and no answer.",
                            ("Reply with a tool call or with your final answer.",))
        return Decision(Action.CONTINUE, "ok")

    def _correct(self, reason: str, instruction: str) -> Decision:
        """Give a corrective instruction, or escalate once corrections have not worked."""
        if self._corrections[reason] >= self.policy.max_corrections:
            return Decision(Action.ESCALATE, reason,
                            f"Corrections did not help ({self._corrections[reason]} given).")
        self._corrections[reason] += 1
        return Decision(Action.CONTINUE, reason, instruction, (instruction,))
