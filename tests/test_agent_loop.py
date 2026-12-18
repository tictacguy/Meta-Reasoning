"""Tests for agent tools and the supervised agent loop, with a scripted backend."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from meta_reasoning import TokenUsage
from meta_reasoning.agent import (
    Action,
    AgentLoop,
    EscalationRequest,
    SupervisionPolicy,
    Tool,
    run_tool,
)


def add(a: int, b: int) -> int:
    return a + b


ADD = Tool("add", "Add two integers.", add,
           {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"]})


def tool_call(name: str, args: Any, call_id: str = "c1") -> dict[str, Any]:
    raw = args if isinstance(args, str) else json.dumps(args)
    return {"id": call_id, "name": name, "arguments": args if isinstance(args, dict) else None,
            "raw_arguments": raw}


class Scripted:
    """Returns the given responses in order and records what it was sent."""

    def __init__(self, *responses: dict[str, Any]) -> None:
        self.responses = list(responses)
        self.sent: list[list[dict[str, Any]]] = []
        self.tools: list[Any] = []

    def chat(self, messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        self.sent.append([dict(m) for m in messages])
        self.tools.append(tools)
        return self.responses.pop(0)


def says(text: str, tokens: int = 0) -> dict[str, Any]:
    return {"content": text, "tool_calls": [], "usage": {"prompt_tokens": tokens}}


def calls(*tool_calls: dict[str, Any]) -> dict[str, Any]:
    return {"content": "", "tool_calls": list(tool_calls)}


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def test_run_tool_returns_text_and_json():
    assert run_tool(ADD, {"a": 2, "b": 3}).output == "5"
    r = run_tool(Tool("echo", "", lambda s: s), {"s": "hi"})
    assert (r.ok, r.output) == (True, "hi")


def test_run_tool_reports_exceptions_and_bad_arguments():
    r = run_tool(ADD, {"a": 1})
    assert not r.ok and r.output.startswith("TypeError")
    r = run_tool(Tool("boom", "", lambda: 1 / 0), {})
    assert not r.ok and "ZeroDivisionError" in r.output


def test_run_tool_times_out():
    slow = Tool("slow", "", lambda: time.sleep(2), timeout=0.05)
    start = time.monotonic()
    r = run_tool(slow, {})
    assert not r.ok and "timed out" in r.output
    assert time.monotonic() - start < 1


def test_run_tool_cuts_long_output():
    r = run_tool(Tool("big", "", lambda: "x" * 50), {}, max_output_chars=10)
    assert r.output.startswith("x" * 10) and "40 more characters" in r.output


@pytest.mark.parametrize("name", ["", "has space", "x" * 65, "semi;colon"])
def test_tool_names_are_validated(name):
    with pytest.raises(ValueError):
        Tool(name, "", add)


def test_tool_spec_uses_the_openai_format():
    assert ADD.spec()["function"]["name"] == "add"
    assert ADD.spec()["function"]["parameters"]["required"] == ["a", "b"]


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------

def test_tool_call_then_answer():
    backend = Scripted(calls(tool_call("add", {"a": 2, "b": 3})), says("5", tokens=4))
    result = AgentLoop(backend, [ADD]).run("What is 2 + 3?")
    assert (result.answer, result.outcome, result.reason) == ("5", "finished", "answered")
    assert backend.tools[0] == [ADD.spec()]
    second = backend.sent[1]
    assert second[-2]["tool_calls"][0]["function"]["name"] == "add"
    assert second[-1] == {"role": "tool", "tool_call_id": "c1", "content": "5"}
    assert result.usage == TokenUsage(4, 0)
    assert [d.action for d in result.decisions] == [Action.CONTINUE, Action.FINISH]


def test_text_sent_together_with_tool_calls_is_not_an_answer():
    backend = Scripted({"content": "Let me add.", "tool_calls": [tool_call("add", {"a": 1, "b": 1})]},
                       says("2"))
    result = AgentLoop(backend, [ADD]).run("1+1")
    assert result.steps[0].answer is None and result.answer == "2"


def test_unknown_tools_and_bad_arguments_are_reported_not_run():
    ran = []
    secret = Tool("secret", "", lambda: ran.append(1))
    backend = Scripted(calls(tool_call("secret", {}), tool_call("add", "{not json", "c2")),
                       says("done"))
    result = AgentLoop(backend, [ADD]).run("task")
    assert ran == []
    outputs = [m["content"] for m in backend.sent[1] if m["role"] == "tool"]
    assert "unknown tool 'secret'" in outputs[0] and "available tools: add" in outputs[0]
    assert outputs[1] == "the arguments are not a JSON object"
    assert not any(r.ok for r in result.steps[0].tool_results)
    assert secret.name not in [t["function"]["name"] for t in backend.tools[0]]


def test_answer_without_required_tool_gets_an_instruction():
    backend = Scripted(says("4"), calls(tool_call("add", {"a": 2, "b": 2})), says("4"))
    policy = SupervisionPolicy(answer_requires_tools=frozenset({"add"}))
    result = AgentLoop(backend, [ADD], policy).run("2+2")
    assert result.outcome == "finished"
    assert "use one of these tools: add" in backend.sent[1][-1]["content"]
    assert backend.sent[1][-2] == {"role": "assistant", "content": "4"}


def test_empty_step_is_retried_without_keeping_the_empty_reply():
    backend = Scripted(says(""), says("ok"))
    result = AgentLoop(backend).run("task")
    assert result.answer == "ok"
    assert [m["role"] for m in backend.sent[1]] == ["system", "user", "user"]
    assert "tool call or with your final answer" in backend.sent[1][-1]["content"]


def test_escalation_with_guidance_continues_and_without_it_stops():
    same = tool_call("add", {"a": 1, "b": 1})
    policy = SupervisionPolicy(max_identical_calls=1, max_corrections=0)
    seen: list[EscalationRequest] = []

    def helper(request: EscalationRequest) -> str | None:
        seen.append(request)
        return "Hint: the answer is 2." if len(seen) == 1 else None

    backend = Scripted(calls(same), calls(same), says("2"))
    result = AgentLoop(backend, [ADD], policy, on_escalate=helper).run("1+1")
    assert result.answer == "2" and seen[0].decision.reason == "repeated_call"
    assert backend.sent[2][-1] == {"role": "user", "content": "Hint: the answer is 2."}

    result = AgentLoop(Scripted(calls(same), calls(same)), [ADD], policy).run("1+1")
    assert (result.outcome, result.reason, result.answer) == ("escalated", "repeated_call", None)


def test_step_limit_stops_the_loop():
    backend = Scripted(*[calls(tool_call("add", {"a": i, "b": 0})) for i in range(3)])
    result = AgentLoop(backend, [ADD], SupervisionPolicy(max_steps=3)).run("loop")
    assert (result.outcome, result.reason) == ("stopped", "step_limit")
    assert len(result.steps) == 3


def test_hooks_see_every_step():
    before: list[int] = []
    after: list[str] = []
    backend = Scripted(calls(tool_call("add", {"a": 1, "b": 2})), says("3"))
    AgentLoop(backend, [ADD], before_step=lambda m: before.append(len(m)),
              after_step=lambda s, d: after.append(d.reason)).run("1+2")
    assert before == [2, 4] and after == ["ok", "answered"]


def test_duplicate_tool_names_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        AgentLoop(Scripted(), [ADD, ADD])
