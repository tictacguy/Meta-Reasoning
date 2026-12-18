"""Tests for the agent supervision policy."""

from __future__ import annotations

import pytest

from meta_reasoning import TokenUsage
from meta_reasoning.agent import (
    Action,
    Step,
    SupervisionPolicy,
    Supervisor,
    ToolCall,
    ToolResult,
)


def call(name: str = "search", ok: bool = True, **arguments: object) -> ToolResult:
    return ToolResult(ToolCall(name, arguments or {"q": "x"}), ok=ok, output="result")


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_an_answer_finishes_the_run():
    sup = Supervisor()
    assert sup.review(Step(tool_results=(call(),))).action is Action.CONTINUE
    d = sup.review(Step(answer="42"))
    assert (d.action, d.reason) == (Action.FINISH, "answered")


def test_answer_needs_a_required_tool_first_then_escalates():
    sup = Supervisor(SupervisionPolicy(answer_requires_tools=frozenset({"calculator"})))
    d = sup.review(Step(answer="42"))
    assert (d.action, d.reason) == (Action.CONTINUE, "answer_without_required_tool")
    assert "calculator" in d.instructions[0]
    d = sup.review(Step(answer="42"))
    assert (d.action, d.reason) == (Action.ESCALATE, "answer_without_required_tool")


def test_a_failed_call_does_not_satisfy_a_required_tool():
    sup = Supervisor(SupervisionPolicy(answer_requires_tools=frozenset({"calculator"})))
    sup.review(Step(tool_results=(call("calculator", ok=False),)))
    assert sup.review(Step(answer="42")).reason == "answer_without_required_tool"
    sup.review(Step(tool_results=(call("calculator"),)))
    assert sup.review(Step(answer="42")).action is Action.FINISH


def test_repeated_identical_calls_are_corrected_then_escalated():
    sup = Supervisor(SupervisionPolicy(max_identical_calls=2))
    assert sup.review(Step(tool_results=(call(q="a"),))).action is Action.CONTINUE
    assert sup.review(Step(tool_results=(call(q="a"),))).action is Action.CONTINUE
    d = sup.review(Step(tool_results=(call(q="a"),)))
    assert (d.action, d.reason) == (Action.CONTINUE, "repeated_call")
    assert "search" in d.instructions[0]
    d = sup.review(Step(tool_results=(call(q="a"),)))
    assert (d.action, d.reason) == (Action.ESCALATE, "repeated_call")


def test_same_tool_with_different_arguments_is_not_a_repeat():
    sup = Supervisor(SupervisionPolicy(max_identical_calls=1))
    for q in "abcd":
        assert sup.review(Step(tool_results=(call(q=q),))).reason == "ok"


def test_argument_order_does_not_hide_a_repeat():
    assert ToolCall("f", {"a": 1, "b": 2}).key() == ToolCall("f", {"b": 2, "a": 1}).key()


def test_consecutive_tool_errors_escalate_and_a_success_resets_them():
    sup = Supervisor(SupervisionPolicy(max_consecutive_tool_errors=2, max_identical_calls=10))
    assert sup.review(Step(tool_results=(call(ok=False),))).action is Action.CONTINUE
    assert sup.review(Step(tool_results=(call(ok=True),))).action is Action.CONTINUE
    assert sup.review(Step(tool_results=(call(ok=False),))).action is Action.CONTINUE
    d = sup.review(Step(tool_results=(call(ok=False),)))
    assert (d.action, d.reason) == (Action.ESCALATE, "tool_errors")


def test_empty_steps_are_retried_then_escalated():
    sup = Supervisor(SupervisionPolicy(max_empty_steps=2))
    d = sup.review(Step())
    assert (d.action, d.reason) == (Action.RETRY, "empty_step")
    assert d.instructions
    d = sup.review(Step())
    assert (d.action, d.reason) == (Action.ESCALATE, "no_progress")


def test_step_limit_stops_the_run():
    sup = Supervisor(SupervisionPolicy(max_steps=2))
    assert sup.review(Step(tool_results=(call(q="a"),))).action is Action.CONTINUE
    d = sup.review(Step(tool_results=(call(q="b"),)))
    assert (d.action, d.reason) == (Action.STOP, "step_limit")


def test_limits_win_over_corrections_but_not_over_an_answer():
    policy = SupervisionPolicy(max_steps=1, answer_requires_tools=frozenset({"calculator"}))
    assert Supervisor(policy).review(Step(answer="42")).reason == "step_limit"
    assert Supervisor(SupervisionPolicy(max_steps=1)).review(Step(answer="42")).action is Action.FINISH


def test_token_budget_counts_reported_usage():
    sup = Supervisor(SupervisionPolicy(max_tokens=100))
    d = sup.review(Step(tool_results=(call(q="a"),), usage=TokenUsage(40, 20)))
    assert d.action is Action.CONTINUE
    d = sup.review(Step(tool_results=(call(q="b"),), usage=TokenUsage(30, 10)))
    assert (d.action, d.reason) == (Action.STOP, "token_budget")
    assert sup.usage.total_tokens == 100


def test_time_limit_uses_the_clock():
    clock = FakeClock()
    sup = Supervisor(SupervisionPolicy(max_seconds=5), clock=clock)
    assert sup.review(Step(tool_results=(call(q="a"),))).action is Action.CONTINUE
    clock.now += 6
    assert sup.review(Step(tool_results=(call(q="b"),))).reason == "time_limit"


def test_decisions_are_recorded_in_order():
    sup = Supervisor(SupervisionPolicy(max_empty_steps=3))
    sup.review(Step())
    sup.review(Step(answer="x"))
    assert [d.reason for d in sup.decisions] == ["empty_step", "answered"]
    assert sup.steps == 2


@pytest.mark.parametrize("kwargs", [
    {"max_steps": 0}, {"max_identical_calls": 0}, {"max_consecutive_tool_errors": 0},
    {"max_empty_steps": 0}, {"max_corrections": -1}, {"max_tokens": 0}, {"max_seconds": 0},
])
def test_invalid_limits_are_rejected(kwargs):
    with pytest.raises(ValueError):
        SupervisionPolicy(**kwargs)
