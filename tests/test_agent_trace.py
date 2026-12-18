"""Tests for the JSON export and the structured log of an agent run."""

from __future__ import annotations

import json
import logging
from typing import Any

from meta_reasoning.agent import AgentLoop, SupervisionPolicy, Tool

SECRET = "s3cr3t-value"


def lookup(key: str) -> str:
    return f"value for {key}: {SECRET}"


LOOKUP = Tool("lookup", "Look up a key.", lookup,
              {"type": "object", "properties": {"key": {"type": "string"}}})


class Scripted:
    def __init__(self, *responses: dict[str, Any]) -> None:
        self.responses = list(responses)

    def chat(self, messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        return self.responses.pop(0)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 0.5
        return self.now


def run(**kwargs: Any):
    backend = Scripted(
        {"content": "", "usage": {"prompt_tokens": 10, "completion_tokens": 2},
         "tool_calls": [{"id": "1", "name": "lookup", "arguments": {"key": SECRET},
                         "raw_arguments": json.dumps({"key": SECRET})}]},
        {"content": f"The answer is {SECRET}", "tool_calls": [],
         "usage": {"prompt_tokens": 20, "completion_tokens": 5}})
    loop = AgentLoop(backend, [LOOKUP], SupervisionPolicy(max_steps=5), clock=Clock(), **kwargs)
    return loop.run(f"Find {SECRET}")


def test_export_has_outcome_totals_policy_and_one_entry_per_step():
    data = run().to_dict()
    assert (data["format"], data["version"]) == ("meta_reasoning.agent.run", 1)
    assert (data["outcome"], data["reason"], data["steps"]) == ("finished", "answered", 2)
    assert data["usage"] == {"input_tokens": 30, "output_tokens": 7, "total_tokens": 37}
    assert data["policy"]["max_steps"] == 5 and data["policy"]["answer_requires_tools"] == []
    first, second = data["trace"]
    assert first["tool_calls"] == [{"name": "lookup", "ok": True,
                                    "output_chars": len(lookup(SECRET))}]
    assert first["decision"]["action"] == "continue"
    assert second["proposed_answer"] and second["decision"]["reason"] == "answered"
    assert first["duration_s"] == 0.5 and data["elapsed_s"] > 0


def test_export_leaves_out_content_by_default():
    text = json.dumps(run().to_dict())
    assert SECRET not in text


def test_export_includes_content_on_request(tmp_path):
    result = run()
    path = tmp_path / "run.json"
    result.save(path, include_content=True)
    data = json.loads(path.read_text())
    assert data["task"] == f"Find {SECRET}" and SECRET in data["answer"]
    assert data["trace"][0]["tool_calls"][0]["arguments"] == {"key": SECRET}
    assert SECRET in data["trace"][0]["tool_calls"][0]["output"]
    assert data["messages"][0]["role"] == "system"


def test_every_decision_is_logged_with_structured_fields_and_no_content(caplog):
    with caplog.at_level(logging.INFO, logger="meta_reasoning.agent"):
        run()
    records = [r for r in caplog.records if r.name == "meta_reasoning.agent"]
    assert [r.meta_reasoning["action"] for r in records] == ["continue", "finish"]
    assert records[0].meta_reasoning["tool_calls"] == ["lookup"]
    assert records[0].meta_reasoning["tokens"] == 12
    assert SECRET not in caplog.text
    assert all(SECRET not in json.dumps(r.meta_reasoning) for r in records)
