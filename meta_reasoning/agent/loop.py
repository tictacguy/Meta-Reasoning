"""A minimal tool-calling agent loop under a supervisor.

Each step sends the conversation and the tool definitions to the model. If the model calls
tools, they run (only the tools given to the loop, each with its timeout) and their results go
back into the conversation. If it replies without tool calls, the reply is its proposed answer.
After every step the ``Supervisor`` decides what happens next; see ``supervision``.

Hooks let the caller watch or adjust the run:

- ``before_step(messages)`` is called before each model call and may append messages;
- ``after_step(step, decision)`` is called after each decision, for logs or traces;
- ``on_escalate(request)`` is called on ``ESCALATE``. It returns guidance to add to the
  conversation (from a person or a stronger model), or None to end the run;
- ``approve(call)`` is called before each call to a ``dangerous`` tool and returns True to
  allow it. Without it, dangerous tools are refused. A refused call is reported to the model
  and counts as a failed tool call for the supervisor.

Each decision is also logged on the ``meta_reasoning.agent`` logger, with structured fields
under the ``meta_reasoning`` attribute of the log record and no prompt or tool content.
``AgentResult.to_dict()`` and ``AgentResult.save()`` export the whole run as JSON.

To supervise an agent loop you already have, use ``Supervisor.review`` directly instead.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from ..usage import TokenUsage
from .supervision import (
    Action,
    Decision,
    Step,
    SupervisionPolicy,
    Supervisor,
    ToolCall,
    ToolResult,
)
from .tools import Tool, run_tool

Messages = list[dict[str, Any]]

logger = logging.getLogger("meta_reasoning.agent")

EXPORT_FORMAT = "meta_reasoning.agent.run"
EXPORT_VERSION = 1

DEFAULT_SYSTEM_PROMPT = (
    "You are an agent that solves the user's task. Call the available tools when they help. "
    "When you have the final answer, reply with the answer only, without calling a tool."
)


class ToolCallingBackend(Protocol):
    """A backend that supports tool calling, such as ``OpenAICompatibleBackend``.

    ``chat`` returns ``content``, ``usage`` and ``tool_calls``, a list of ``{"id", "name",
    "arguments", "raw_arguments"}`` with ``arguments`` None when they are not a JSON object.
    """

    def chat(self, messages: Messages,
             tools: list[dict[str, Any]] | None = None) -> dict[str, Any]: ...


@dataclass(frozen=True)
class EscalationRequest:
    """What ``on_escalate`` receives: the decision and a copy of the conversation so far."""

    decision: Decision
    messages: Messages
    steps: int


@dataclass
class AgentResult:
    """The outcome of a run.

    ``outcome`` is ``finished`` (an answer was accepted), ``stopped`` (a limit was reached) or
    ``escalated`` (escalation without guidance). ``reason`` is the last decision's reason code.
    """

    answer: str | None
    outcome: Literal["finished", "stopped", "escalated"]
    reason: str
    steps: list[Step] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    messages: Messages = field(default_factory=list)
    task: str = ""
    policy: SupervisionPolicy = field(default_factory=SupervisionPolicy)
    elapsed_s: float = 0.0

    def to_dict(self, include_content: bool = False) -> dict[str, Any]:
        """The run as a JSON-ready dict: outcome, totals, policy, and each step with its decision.

        By default no content is included: not the task, the answer, the tool arguments or the
        tool outputs, only tool names, outcomes and lengths. These can hold personal or secret
        data. Pass ``include_content=True`` to include them, and the full conversation.
        """
        policy = asdict(self.policy)
        policy["answer_requires_tools"] = sorted(self.policy.answer_requires_tools)
        out: dict[str, Any] = {
            "format": EXPORT_FORMAT,
            "version": EXPORT_VERSION,
            "outcome": self.outcome,
            "reason": self.reason,
            "steps": len(self.steps),
            "elapsed_s": round(self.elapsed_s, 3),
            "usage": _usage(self.usage),
            "answer_chars": len(self.answer) if self.answer is not None else None,
            "policy": policy,
            "trace": [_step(i, s, d, include_content)
                      for i, (s, d) in enumerate(zip(self.steps, self.decisions), 1)],
        }
        if include_content:
            out["task"] = self.task
            out["answer"] = self.answer
            out["messages"] = self.messages
        return out

    def save(self, path: str | Path, include_content: bool = False) -> None:
        """Write ``to_dict()`` to a JSON file. See ``to_dict`` about content."""
        Path(path).write_text(json.dumps(self.to_dict(include_content), indent=2, default=str))


class AgentLoop:
    """Runs an agent on a task with tools, under a supervision policy."""

    def __init__(
        self,
        backend: ToolCallingBackend,
        tools: Sequence[Tool] = (),
        policy: SupervisionPolicy | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        before_step: Callable[[Messages], None] | None = None,
        after_step: Callable[[Step, Decision], None] | None = None,
        on_escalate: Callable[[EscalationRequest], str | None] | None = None,
        approve: Callable[[ToolCall], bool] | None = None,
        max_output_chars: int = 4000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        names = [t.name for t in tools]
        if len(set(names)) != len(names):
            raise ValueError("tool names must be unique")
        self._backend = backend
        self._tools = {t.name: t for t in tools}
        self._specs = [t.spec() for t in tools] or None
        self.policy = policy or SupervisionPolicy()
        self._system_prompt = system_prompt
        self._before_step = before_step
        self._after_step = after_step
        self._on_escalate = on_escalate
        self._approve = approve
        self._max_output_chars = max_output_chars
        self._clock = clock

    def run(self, task: str) -> AgentResult:
        supervisor = Supervisor(self.policy, clock=self._clock)
        messages: Messages = [{"role": "system", "content": self._system_prompt},
                              {"role": "user", "content": task}]
        steps: list[Step] = []
        started = self._clock()

        def result(answer: str | None, outcome: Literal["finished", "stopped", "escalated"],
                   reason: str) -> AgentResult:
            return AgentResult(answer, outcome, reason, steps, list(supervisor.decisions),
                               supervisor.usage, messages, task, self.policy,
                               self._clock() - started)

        while True:
            if self._before_step:
                self._before_step(messages)
            step_started = self._clock()
            response = self._backend.chat(messages, self._specs)
            content = str(response.get("content") or "")
            calls = list(response.get("tool_calls") or [])

            results, tool_messages = self._run_calls(calls)
            answer = (content.strip() or None) if not calls else None
            step = Step(tuple(results), answer, TokenUsage.from_response(response),
                        self._clock() - step_started)
            steps.append(step)
            decision = supervisor.review(step)
            _log(len(steps), step, decision)
            if self._after_step:
                self._after_step(step, decision)

            if decision.action is Action.RETRY:
                messages.append(_note(decision))
                continue
            messages.append(_assistant_message(content, calls))
            messages.extend(tool_messages)

            if decision.action is Action.FINISH:
                return result(answer, "finished", decision.reason)
            if decision.action is Action.STOP:
                return result(None, "stopped", decision.reason)
            if decision.action is Action.ESCALATE:
                guidance = None
                if self._on_escalate:
                    guidance = self._on_escalate(
                        EscalationRequest(decision, [dict(m) for m in messages], len(steps)))
                if guidance is None:
                    return result(None, "escalated", decision.reason)
                messages.append({"role": "user", "content": guidance})
                continue
            if decision.instructions:
                messages.append(_note(decision))

    def _run_calls(self, calls: list[dict[str, Any]]) -> tuple[list[ToolResult], Messages]:
        results: list[ToolResult] = []
        tool_messages: Messages = []
        for c in calls:
            name = str(c.get("name", ""))
            args = c.get("arguments")
            tool = self._tools.get(name)
            if tool is None:
                available = ", ".join(sorted(self._tools)) or "none"
                r = ToolResult(ToolCall(name, args or {}), ok=False,
                               output=f"unknown tool {name!r}; available tools: {available}")
            elif not isinstance(args, dict):
                r = ToolResult(ToolCall(name, {}), ok=False,
                               output="the arguments are not a JSON object")
            elif tool.dangerous and not self._approved(ToolCall(name, args)):
                r = ToolResult(ToolCall(name, args), ok=False,
                               output=f"the call to {name!r} was not approved")
            else:
                r = run_tool(tool, args, self._max_output_chars)
            results.append(r)
            tool_messages.append({"role": "tool", "tool_call_id": str(c.get("id", "")),
                                  "content": r.output})
        return results, tool_messages

    def _approved(self, call: ToolCall) -> bool:
        """Ask the approval callback. No callback, or a callback that fails, means no."""
        if self._approve is None:
            return False
        try:
            return self._approve(call) is True
        except Exception:  # a broken approver must not let the call through
            logger.warning("approval callback failed for %r; the call is refused", call.name,
                           exc_info=True)
            return False


def _assistant_message(content: str, calls: list[dict[str, Any]]) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": str(c.get("id", "")), "type": "function",
             "function": {"name": str(c.get("name", "")),
                          "arguments": str(c.get("raw_arguments", "{}"))}}
            for c in calls]
    return message


def _usage(u: TokenUsage) -> dict[str, int]:
    return {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "total_tokens": u.total_tokens}


def _step(n: int, step: Step, decision: Decision, include_content: bool) -> dict[str, Any]:
    calls = []
    for r in step.tool_results:
        c: dict[str, Any] = {"name": r.call.name, "ok": r.ok, "output_chars": len(r.output)}
        if include_content:
            c["arguments"] = dict(r.call.arguments)
            c["output"] = r.output
        calls.append(c)
    out: dict[str, Any] = {
        "step": n,
        "duration_s": round(step.duration_s, 3),
        "usage": _usage(step.usage),
        "tool_calls": calls,
        "proposed_answer": step.answer is not None,
        "decision": {"action": decision.action.value, "reason": decision.reason,
                     "message": decision.message, "instructions": list(decision.instructions)},
    }
    if include_content:
        out["answer"] = step.answer
    return out


def _log(n: int, step: Step, decision: Decision) -> None:
    fields = {"step": n, "action": decision.action.value, "reason": decision.reason,
              "tool_calls": [r.call.name for r in step.tool_results],
              "tool_errors": sum(not r.ok for r in step.tool_results),
              "tokens": step.usage.total_tokens, "duration_s": round(step.duration_s, 3)}
    logger.info("agent step %d: %s (%s)", n, decision.action.value, decision.reason,
                extra={"meta_reasoning": fields})


def _note(decision: Decision) -> dict[str, Any]:
    """The supervisor's instructions, as a user message the model will read."""
    return {"role": "user", "content": " ".join(decision.instructions)}
