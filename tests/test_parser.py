"""Property-based tests for the model output parser (issue #18)."""

from __future__ import annotations

import json
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from meta_reasoning import (
    CognitiveMove,
    StructuredOutput,
    Substrate,
    protocol_json_schema,
)

STATUSES = {"parsed", "repaired", "unstructured"}

json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=8), inner, max_size=4),
    max_leaves=12,
)

valid_traces = st.fixed_dictionaries({
    "moves": st.lists(st.sampled_from([m.value for m in CognitiveMove]), min_size=1, max_size=5),
    "depth": st.integers(min_value=0, max_value=20),
    "confidence_markers": st.integers(min_value=0, max_value=20),
    "abstraction_level": st.sampled_from(["low", "medium", "high"]),
})
valid_payloads = st.fixed_dictionaries({"content": st.text(max_size=40), "reasoning_trace": valid_traces})
# Prose around the object, without braces so it cannot contain another JSON object.
prose = st.text(alphabet=st.characters(blacklist_characters="{}`", blacklist_categories=("Cs",)),
                max_size=40)


def _check(out: StructuredOutput) -> None:
    assert isinstance(out.content, str)
    assert out.reasoning_trace.moves
    assert out.parse_status in STATUSES


@settings(max_examples=300)
@given(st.text(max_size=300))
def test_any_text_parses_without_raising(text: str) -> None:
    _check(Substrate._parse({"content": text}))


@settings(max_examples=200)
@given(json_values)
def test_any_json_value_parses_without_raising(value: Any) -> None:
    _check(Substrate._parse({"content": json.dumps(value)}))
    _check(Substrate._parse({"content": value}))  # backends that return non-string content


@settings(max_examples=200)
@given(st.dictionaries(st.sampled_from(["content", "reasoning_trace", "x"]), json_values, max_size=3))
def test_objects_with_arbitrary_field_values_parse_without_raising(obj: dict[str, Any]) -> None:
    _check(Substrate._parse({"content": json.dumps(obj)}))


@given(valid_payloads)
def test_a_valid_object_is_parsed_as_is(payload: dict[str, Any]) -> None:
    out = Substrate._parse({"content": json.dumps(payload)})
    assert out.parse_status == "parsed"
    assert out.content == payload["content"]
    assert [m.value for m in out.reasoning_trace.moves] == payload["reasoning_trace"]["moves"]


@given(valid_payloads, prose, prose, st.booleans())
def test_a_valid_object_inside_text_or_a_fence_is_repaired(
    payload: dict[str, Any], before: str, after: str, fenced: bool
) -> None:
    body = json.dumps(payload)
    text = f"{before}\n```json\n{body}\n```\n{after}" if fenced else f"{before}\n{body}\n{after}"
    out = Substrate._parse({"content": text})
    assert out.parse_status in {"parsed", "repaired"}
    assert out.content == payload["content"]
    assert [m.value for m in out.reasoning_trace.moves] == payload["reasoning_trace"]["moves"]


def test_json_in_prose_without_protocol_keys_is_not_taken_as_the_answer() -> None:
    out = Substrate._parse({"content": 'The config is {"a": 1}, so the answer is 4.'})
    assert out.parse_status == "unstructured"
    assert out.content == 'The config is {"a": 1}, so the answer is 4.'


def test_invalid_fields_mark_the_output_as_repaired() -> None:
    out = Substrate._parse({"content": json.dumps(
        {"content": "4", "reasoning_trace": {"moves": ["deduction", "guessing"], "depth": -1}})})
    assert out.parse_status == "repaired"
    assert out.reasoning_trace.moves == [CognitiveMove.DEDUCTION]


def test_schema_describes_the_protocol() -> None:
    schema = protocol_json_schema()
    assert set(schema["required"]) == {"content", "reasoning_trace"}
    trace = schema["$defs"]["ReasoningTrace"]
    assert {"moves", "depth", "confidence_markers", "abstraction_level"} <= set(trace["properties"])
