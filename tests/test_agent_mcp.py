"""Tests for MCP tools, against a local MCP server over stdio. No network."""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

import pytest

pytest.importorskip("mcp")

from meta_reasoning import MCPToolError  # noqa: E402
from meta_reasoning.agent import AgentLoop, Tool, ToolCall, run_tool  # noqa: E402
from meta_reasoning.agent.mcp import check_arguments, mcp_tools  # noqa: E402

SERVER = [str(Path(__file__).parent / "fixtures" / "mcp_server.py")]


@pytest.fixture
def errlog(tmp_path: Path) -> Iterator[TextIO]:
    with open(tmp_path / "server.err", "w") as f:  # the server's stderr, kept out of the output
        yield f


def tools(errlog: TextIO, **kwargs: Any) -> Any:
    kwargs.setdefault("allow", ["add"])
    return mcp_tools(sys.executable, SERVER, errlog=errlog, startup_timeout=30, **kwargs)


def by_name(ts: list[Tool]) -> dict[str, Tool]:
    return {t.name: t for t in ts}


# ---------------------------------------------------------------------------
# Exposure and trust
# ---------------------------------------------------------------------------

def test_only_allowed_tools_are_exposed_and_untrusted_ones_are_dangerous(errlog):
    with tools(errlog, allow=["add", "echo"], trusted=["add"]) as ts:
        assert [(t.name, t.dangerous) for t in ts] == [("add", False), ("echo", True)]
        assert by_name(ts)["add"].parameters["required"] == ["a", "b"]
        assert all(len(t.description) <= 300 for t in ts)


def test_prefix_is_added_to_names(errlog):
    with tools(errlog, prefix="notes_") as ts:
        assert ts[0].name == "notes_add"
        assert run_tool(ts[0], {"a": 1, "b": 2}).output == "3"


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"allow": []}, "at least one"),
    ({"allow": ["add"], "trusted": ["echo"]}, "must also be allowed"),
    ({"allow": ["missing_tool"]}, "does not offer: missing_tool"),
    ({"allow": ["dotted.name"]}, "must be 1-64"),
])
def test_bad_configuration_is_rejected(errlog, kwargs, message):
    with pytest.raises(ValueError, match=message), tools(errlog, **kwargs):
        pass


# ---------------------------------------------------------------------------
# Calls
# ---------------------------------------------------------------------------

def test_calls_return_results_and_validate_arguments_first(errlog):
    with tools(errlog, allow=["add"]) as ts:
        add = ts[0]
        assert (run_tool(add, {"a": 2, "b": 3}).ok, run_tool(add, {"a": 2, "b": 3}).output) == (True, "5")
        for bad, message in [({"a": "2", "b": 3}, "must be of type integer"),
                             ({"a": 2}, "missing required argument 'b'"),
                             ({"a": 1, "b": 2, "c": 3}, "unknown arguments: c"),
                             ({"a": True, "b": 2}, "must be of type integer")]:
            r = run_tool(add, bad)
            assert not r.ok and message in r.output


def test_a_failing_tool_becomes_a_typed_error(errlog):
    with tools(errlog, allow=["fail"]) as ts:
        r = run_tool(ts[0], {})
        assert not r.ok and r.output.startswith("MCPToolError") and "failed" in r.output


def test_long_output_is_cut(errlog):
    with tools(errlog, allow=["big"], max_output_chars=100) as ts:
        r = run_tool(ts[0], {"size": 10_000}, max_output_chars=10_000)
        assert r.ok and r.output.startswith("x" * 100) and "cut at 100 characters" in r.output


def test_call_timeout(errlog):
    with tools(errlog, allow=["slow"], call_timeout=0.5) as ts:
        start = time.monotonic()
        r = run_tool(ts[0], {"seconds": 5})
        assert not r.ok and "did not answer within 0.5 s" in r.output
        assert time.monotonic() - start < 4


def test_tools_cannot_be_called_after_the_server_is_closed(errlog):
    with tools(errlog, allow=["echo"]) as ts:
        pass
    with pytest.raises(MCPToolError, match="closed"):
        ts[0].function(text="hi")


# ---------------------------------------------------------------------------
# Server process
# ---------------------------------------------------------------------------

def test_server_gets_a_minimal_environment_by_default(errlog, monkeypatch):
    monkeypatch.setenv("MR_TEST_SECRET", "do-not-pass")
    with tools(errlog, allow=["has_env"]) as ts:
        assert run_tool(ts[0], {"name": "MR_TEST_SECRET"}).output == "false"
        assert run_tool(ts[0], {"name": "PATH"}).output == "true"
    with tools(errlog, allow=["has_env"], env={"MR_TEST_SECRET": "1"}) as ts:
        assert run_tool(ts[0], {"name": "MR_TEST_SECRET"}).output == "true"


def test_a_server_that_never_answers_times_out_at_startup_and_is_stopped(errlog, tmp_path):
    pid_file = tmp_path / "pid"
    script = (f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
              "time.sleep(60)")
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="did not start within 2 s"), \
            mcp_tools(sys.executable, ["-c", script], allow=["x"], startup_timeout=2,
                      errlog=errlog):
        pass
    assert time.monotonic() - start < 15
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _alive(pid), "the server process was left running"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_server_that_exits_at_once_raises(errlog):
    with pytest.raises(Exception), \
            mcp_tools(sys.executable, ["-c", "pass"], allow=["x"], startup_timeout=10,
                      errlog=errlog):
        pass


# ---------------------------------------------------------------------------
# Approval in the agent loop
# ---------------------------------------------------------------------------

class Scripted:
    def __init__(self, *responses: dict[str, Any]) -> None:
        self.responses = list(responses)
        self.sent: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        self.sent.append([dict(m) for m in messages])
        return self.responses.pop(0)


def delete_then_answer() -> Scripted:
    args = {"note_id": "n1"}
    return Scripted({"content": "", "tool_calls": [{"id": "1", "name": "delete_note",
                                                    "arguments": args,
                                                    "raw_arguments": json.dumps(args)}]},
                    {"content": "done", "tool_calls": []})


def tool_output(backend: Scripted) -> str:
    return next(m["content"] for m in backend.sent[1] if m["role"] == "tool")


def test_untrusted_mcp_tools_are_refused_without_an_approver(errlog):
    with tools(errlog, allow=["delete_note"]) as ts:
        backend = delete_then_answer()
        result = AgentLoop(backend, ts).run("delete n1")
        assert tool_output(backend) == "the call to 'delete_note' was not approved"
        assert not result.steps[0].tool_results[0].ok


def test_approver_decides_and_sees_the_call(errlog):
    seen: list[ToolCall] = []

    def approve(call: ToolCall) -> bool:
        seen.append(call)
        return True

    with tools(errlog, allow=["delete_note"]) as ts:
        backend = delete_then_answer()
        AgentLoop(backend, ts, approve=approve).run("delete n1")
        assert tool_output(backend) == "deleted n1"
        assert seen == [ToolCall("delete_note", {"note_id": "n1"})]

        backend = delete_then_answer()
        AgentLoop(backend, ts, approve=lambda call: False).run("delete n1")
        assert tool_output(backend) == "the call to 'delete_note' was not approved"


def test_an_approver_that_fails_refuses_the_call(errlog):
    def broken(call: ToolCall) -> bool:
        raise RuntimeError("approval service down")

    with tools(errlog, allow=["delete_note"]) as ts:
        backend = delete_then_answer()
        AgentLoop(backend, ts, approve=broken).run("delete n1")
        assert tool_output(backend) == "the call to 'delete_note' was not approved"


def test_an_approver_must_return_true_not_just_something_truthy(errlog):
    with tools(errlog, allow=["delete_note"]) as ts:
        backend = delete_then_answer()
        AgentLoop(backend, ts, approve=lambda call: "yes").run("delete n1")  # type: ignore[arg-type,return-value]
        assert tool_output(backend) == "the call to 'delete_note' was not approved"


def test_trusted_mcp_tools_run_without_approval(errlog):
    with tools(errlog, allow=["delete_note"], trusted=["delete_note"]) as ts:
        backend = delete_then_answer()
        AgentLoop(backend, ts).run("delete n1")
        assert tool_output(backend) == "deleted n1"


# ---------------------------------------------------------------------------
# Argument checks on their own
# ---------------------------------------------------------------------------

def test_check_arguments_allows_extra_properties_only_when_the_schema_says_so():
    schema = {"type": "object", "properties": {"a": {"type": "number"}}}
    assert check_arguments(schema, {"a": 1}) is None
    assert check_arguments(schema, {"a": 1.5}) is None
    assert check_arguments(schema, {"b": 1}) == "unknown arguments: b"
    assert check_arguments({**schema, "additionalProperties": True}, {"b": 1}) is None
    assert check_arguments({"properties": {"x": {"anyOf": []}}}, {"x": object()}) is None
