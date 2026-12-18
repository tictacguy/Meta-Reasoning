"""Tests for the Meta-Reasoning SDK core components."""

import json
from typing import Any

import pytest

from meta_reasoning import (
    CognitiveController,
    CognitiveEngine,
    CognitiveMove,
    EpistemicLedger,
    LedgerEntry,
    Mutation,
    MutationType,
    ReasoningTrace,
    StructuredOutput,
    compute_metrics,
    generate_mutations,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _trace(moves: list[CognitiveMove], depth: int = 3) -> ReasoningTrace:
    return ReasoningTrace(
        moves=moves, depth=depth, confidence_markers=1, abstraction_level="medium"
    )


def _output(moves: list[CognitiveMove] | None = None) -> StructuredOutput:
    moves = moves or [CognitiveMove.DEDUCTION, CognitiveMove.DEDUCTION, CognitiveMove.DEDUCTION]
    return StructuredOutput(
        content="test",
        reasoning_trace=_trace(moves),
    )


class MockBackend:
    def __init__(self, moves: list[CognitiveMove] | None = None):
        self._moves = moves or [CognitiveMove.DEDUCTION] * 3

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        resp = {
            "content": "mock",
            "reasoning_trace": {
                "moves": [m.value for m in self._moves],
                "depth": 3,
                "confidence_markers": 1,
                "abstraction_level": "medium",
            },
        }
        return {"content": json.dumps(resp)}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_entropy_single_move(self):
        trace = _trace([CognitiveMove.DEDUCTION] * 4)
        m = compute_metrics(trace, [], [])
        assert m.entropy == 0.0

    def test_entropy_diverse_moves(self):
        trace = _trace([CognitiveMove.DEDUCTION, CognitiveMove.ANALOGY, CognitiveMove.ABDUCTION])
        m = compute_metrics(trace, [], [])
        assert m.entropy > 1.0

    def test_dominant_move_detected(self):
        trace = _trace([CognitiveMove.DEDUCTION] * 3 + [CognitiveMove.ANALOGY])
        m = compute_metrics(trace, [], [])
        assert m.dominant_move == CognitiveMove.DEDUCTION

    def test_constraint_violation_ban(self):
        trace = _trace([CognitiveMove.DEDUCTION])
        ban = Mutation(type=MutationType.BAN, target=CognitiveMove.DEDUCTION)
        m = compute_metrics(trace, [], [ban])
        assert m.constraint_violations == 1

    def test_constraint_violation_require(self):
        trace = _trace([CognitiveMove.DEDUCTION])
        req = Mutation(type=MutationType.REQUIRE, target=CognitiveMove.ANALOGY)
        m = compute_metrics(trace, [], [req])
        assert m.constraint_violations == 1


# ---------------------------------------------------------------------------
# Mutations
# ---------------------------------------------------------------------------

class TestMutations:
    def test_bans_dominant_move(self):
        from meta_reasoning.types import CognitiveMetrics
        metrics = CognitiveMetrics(
            entropy=0.5, strategy_repetition=0.0, depth_without_novelty=0,
            constraint_violations=0, premature_closure=0.3,
            dominant_move=CognitiveMove.DEDUCTION,
        )
        muts = generate_mutations(metrics, cycle=1)
        bans = [m for m in muts if m.type == MutationType.BAN]
        assert len(bans) >= 1
        assert bans[0].target == CognitiveMove.DEDUCTION

    def test_requires_contradiction_on_premature_closure(self):
        from meta_reasoning.types import CognitiveMetrics
        metrics = CognitiveMetrics(
            entropy=2.0, strategy_repetition=0.0, depth_without_novelty=0,
            constraint_violations=0, premature_closure=0.8,
            dominant_move=None,
        )
        muts = generate_mutations(metrics, cycle=1)
        types = [m.type for m in muts]
        assert MutationType.REQUIRE_CONTRADICTION in types


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------

class TestLedger:
    def test_record_and_retrieve(self):
        ledger = EpistemicLedger()
        entry = LedgerEntry(
            cycle=1,
            trace=_trace([CognitiveMove.DEDUCTION]),
            metrics=compute_metrics(_trace([CognitiveMove.DEDUCTION]), [], []),
            mutations_applied=[],
            outcome="continued",
        )
        ledger.record(entry)
        assert ledger.size == 1

    def test_failures_filter(self):
        ledger = EpistemicLedger()
        for i, outcome in enumerate(["continued", "failed", "continued"], 1):
            entry = LedgerEntry(
                cycle=i,
                trace=_trace([CognitiveMove.DEDUCTION]),
                metrics=compute_metrics(_trace([CognitiveMove.DEDUCTION]), [], []),
                mutations_applied=[],
                outcome=outcome,
                failure_reason="test" if outcome == "failed" else None,
            )
            ledger.record(entry)
        assert len(ledger.failures()) == 1

    def test_save_load(self, tmp_path):
        ledger = EpistemicLedger()
        entry = LedgerEntry(
            cycle=1,
            trace=_trace([CognitiveMove.ANALOGY]),
            metrics=compute_metrics(_trace([CognitiveMove.ANALOGY]), [], []),
            mutations_applied=[],
            outcome="continued",
        )
        ledger.record(entry)
        path = tmp_path / "ledger.json"
        ledger.save(path)

        loaded = EpistemicLedger()
        loaded.load(path)
        assert loaded.size == 1
        assert loaded.entries[0].trace.moves == [CognitiveMove.ANALOGY]


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

class TestController:
    def test_observe_and_decide(self):
        ctrl = CognitiveController()
        output = _output()
        metrics = ctrl.observe(output)
        outcome = ctrl.decide(output, metrics)
        assert outcome in ("continued", "failed", "terminated")
        assert ctrl.cycle == 1

    def test_generates_mutations_after_decide(self):
        ctrl = CognitiveController()
        output = _output([CognitiveMove.DEDUCTION] * 5)
        metrics = ctrl.observe(output)
        ctrl.decide(output, metrics)
        assert len(ctrl.active_mutations) > 0


# ---------------------------------------------------------------------------
# Engine (integration)
# ---------------------------------------------------------------------------

class TestEngine:
    def test_full_loop_completes(self):
        engine = CognitiveEngine(backend=MockBackend(), max_cycles=4)
        result = engine.run("Test task")
        assert len(result.cycles) > 0
        assert result.final_outcome in ("continued", "failed", "terminated", "max_cycles_reached")

    def test_ledger_populated(self):
        engine = CognitiveEngine(backend=MockBackend(), max_cycles=3)
        engine.run("Test task")
        assert engine.ledger.size > 0


# ---------------------------------------------------------------------------
# Substrate output parsing
# ---------------------------------------------------------------------------

from meta_reasoning import Substrate  # noqa: E402


def _parse(payload: Any) -> StructuredOutput:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return Substrate._parse({"content": text})


def test_parse_valid_output():
    out = _parse({"content": "42", "reasoning_trace": {
        "moves": ["deduction", "analogy"], "depth": 2, "confidence_markers": 1,
        "abstraction_level": "medium"}})
    assert out.content == "42"
    assert out.reasoning_trace.moves == [CognitiveMove.DEDUCTION, CognitiveMove.ANALOGY]
    assert out.reasoning_trace.depth == 2


def test_parse_trace_given_as_list_does_not_crash(caplog):
    with caplog.at_level("WARNING"):
        out = _parse({"content": "42", "reasoning_trace": [{"moves": ["deduction"]}]})
    assert out.content == "42"
    assert out.reasoning_trace.moves == [CognitiveMove.ASSUMPTION]
    assert "not a JSON object" in caplog.text


def test_parse_warns_about_moves_outside_taxonomy(caplog):
    with caplog.at_level("WARNING"):
        out = _parse({"content": "x", "reasoning_trace": {
            "moves": ["deduction", "Quadratic Formula", {"bad": 1}], "depth": 1}})
    assert out.reasoning_trace.moves == [CognitiveMove.DEDUCTION]
    assert "Quadratic Formula" in caplog.text


def test_parse_non_object_json_is_unstructured():
    out = _parse("[1, 2, 3]")
    assert out.content == "[1, 2, 3]"
    assert out.reasoning_trace.moves == [CognitiveMove.ASSUMPTION]


def test_parse_tolerates_bad_numbers_and_content_types():
    out = _parse({"content": {"answer": 3}, "reasoning_trace": {
        "moves": "deduction", "depth": "deep", "confidence_markers": -2}})
    assert json.loads(out.content) == {"answer": 3}
    assert out.reasoning_trace.depth == 1
    assert out.reasoning_trace.confidence_markers == 0
    assert out.reasoning_trace.moves == [CognitiveMove.ASSUMPTION]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

from meta_reasoning import BackendError, MetaReasoningError


def test_error_hierarchy():
    assert issubclass(BackendError, MetaReasoningError)


def test_backend_exception_is_wrapped_with_its_cause():
    class Broken:
        def generate(self, messages):
            raise TimeoutError("no answer")

    with pytest.raises(BackendError) as info:
        Substrate(Broken()).generate(task="t")
    assert isinstance(info.value.__cause__, TimeoutError)
    with pytest.raises(BackendError):
        CognitiveEngine(backend=Broken(), max_cycles=2).run("t")


def test_backend_returning_a_non_dict_is_an_error():
    class Wrong:
        def generate(self, messages):
            return "plain text"

    with pytest.raises(BackendError, match="expected a dict"):
        Substrate(Wrong()).generate(task="t")


# ---------------------------------------------------------------------------
# Packaging
# ---------------------------------------------------------------------------

def test_version_is_exposed():
    import meta_reasoning

    assert isinstance(meta_reasoning.__version__, str) and meta_reasoning.__version__


def test_py_typed_marker_is_present():
    from importlib.resources import files

    assert files("meta_reasoning").joinpath("py.typed").is_file()
