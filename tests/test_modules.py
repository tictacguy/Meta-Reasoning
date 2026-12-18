"""Behavior tests for the runtime, debugger, benchmark and hallucination modules."""

import json
from typing import Any

import pytest

from meta_reasoning import (
    CognitiveMetrics,
    CognitiveMove,
    Mutation,
    MutationType,
    ReasoningBudget,
    ReasoningDebugger,
    ReasoningRuntime,
    assess_hallucination_risk,
    benchmark_models,
    fingerprint_from_result,
)
from meta_reasoning.engine import EngineResult
from meta_reasoning.runtime import CognitiveState, FailureType, default_transition_policy


class ScriptedBackend:
    """Returns the given move lists in order, repeating the last one."""

    def __init__(self, script: list[list[str]], depth: int = 3) -> None:
        self.script, self.depth, self.calls = script, depth, 0

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        moves = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return {"content": json.dumps({
            "content": f"answer {self.calls}",
            "reasoning_trace": {"moves": moves, "depth": self.depth, "confidence_markers": 1,
                                "abstraction_level": "medium"},
        })}


DIVERSE = [["deduction", "analogy", "abduction", "contradiction"],
           ["induction", "enumeration", "compression", "assumption"],
           ["narrative_simulation", "contradiction", "analogy", "induction"]]
STUCK = [["deduction", "deduction", "deduction"]]


def _metrics(**kw: Any) -> CognitiveMetrics:
    base: dict[str, Any] = {"entropy": 2.0, "strategy_repetition": 0.0, "depth_without_novelty": 0,
                            "constraint_violations": 0, "premature_closure": 0.2, "dominant_move": None}
    base.update(kw)
    return CognitiveMetrics(**base)


# ---------------------------------------------------------------------------
# Hallucination risk
# ---------------------------------------------------------------------------

def test_hallucination_risk_is_zero_for_healthy_metrics():
    risk = assess_hallucination_risk(_metrics(), confidence_markers=1, depth=4)
    assert risk.score == 0.0 and risk.triggers == [] and risk.preventive_mutations == []


def test_hallucination_risk_combines_all_triggers_and_caps_score():
    m = _metrics(entropy=0.0, dominant_move=CognitiveMove.DEDUCTION, premature_closure=0.9,
                 depth_without_novelty=3)
    risk = assess_hallucination_risk(m, confidence_markers=5, depth=1)
    assert risk.score == 1.0
    assert len(risk.triggers) == 4
    types = [mu.type for mu in risk.preventive_mutations]
    assert MutationType.REQUIRE_CONTRADICTION in types
    assert MutationType.BAN in types and MutationType.INVERT_CAUSALITY in types


# ---------------------------------------------------------------------------
# Benchmark and fingerprint
# ---------------------------------------------------------------------------

def test_fingerprint_of_empty_result_has_defaults():
    fp = fingerprint_from_result("m", EngineResult())
    assert fp.total_cycles == 0 and fp.move_distribution == {}


def test_benchmark_compares_backends():
    bench = benchmark_models({"diverse": ScriptedBackend(DIVERSE), "stuck": ScriptedBackend(STUCK)},
                             task="t", max_cycles=4)
    by_name = {fp.model_name: fp for fp in bench.fingerprints}
    assert set(by_name) == {"diverse", "stuck"}
    for fp in bench.fingerprints:
        assert sum(fp.move_distribution.values()) == pytest.approx(1.0)
    stuck = by_name["stuck"]
    assert stuck.dominant_moves == ["deduction"]
    assert stuck.collapse_points == [stuck.total_cycles]  # the engine stops on the stalled cycle
    assert stuck.stall_rate == pytest.approx(1 / stuck.total_cycles)
    table = bench.comparison_table()
    assert "diverse" in table and "stuck" in table


# ---------------------------------------------------------------------------
# Debugger
# ---------------------------------------------------------------------------

def test_debugger_records_one_snapshot_per_cycle():
    dbg = ReasoningDebugger(ScriptedBackend(DIVERSE), max_cycles=3)
    result = dbg.run("t")
    assert [s.cycle for s in dbg.snapshots] == [c.cycle for c in result.cycles]
    assert dbg.rewind_to(2) is dbg.snapshots[1]
    assert dbg.rewind_to(99) is None
    assert "=== Cycle 1" in dbg.explain_all()


def test_debugger_breakpoint_stops_the_run():
    dbg = ReasoningDebugger(ScriptedBackend(DIVERSE), max_cycles=5)
    dbg.add_breakpoint(lambda cycle, metrics, mutations: cycle == 2)
    result = dbg.run("t")
    assert result.final_outcome == "breakpoint"
    assert len(dbg.snapshots) == 2


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------

def test_budget_accounting():
    b = ReasoningBudget(max_cycles=2, max_tokens=1000)
    assert not b.exhausted
    b.consume_cycle(token_estimate=100)
    assert b.remaining["cycles"] == 1 and b.remaining["tokens"] == 900
    b.consume_cycle()
    assert b.exhausted and b.remaining["cycles"] == 0


@pytest.mark.parametrize("state, metrics, expected", [
    (CognitiveState.INITIAL, {}, CognitiveState.ANALYSIS),
    (CognitiveState.ANALYSIS, {"premature_closure": 0.9}, CognitiveState.REFLECTION),
    (CognitiveState.ANALYSIS, {}, CognitiveState.HYPOTHESIS),
    (CognitiveState.HYPOTHESIS, {"entropy": 0.5}, CognitiveState.REFLECTION),
    (CognitiveState.HYPOTHESIS, {}, CognitiveState.VALIDATION),
    (CognitiveState.VALIDATION, {"strategy_repetition": 0.8}, CognitiveState.REFLECTION),
    (CognitiveState.VALIDATION, {}, CognitiveState.FINAL),
    (CognitiveState.REFLECTION, {"depth_without_novelty": 2}, CognitiveState.FINAL),
    (CognitiveState.REFLECTION, {}, CognitiveState.HYPOTHESIS),
    (CognitiveState.ANALYSIS, {"constraint_violations": 3}, CognitiveState.FAILED),
])
def test_default_transition_policy(state, metrics, expected):
    assert default_transition_policy(state, _metrics(**metrics), ReasoningBudget()) == expected


def test_transition_policy_respects_exhausted_budget():
    b = ReasoningBudget(max_cycles=0)
    assert default_transition_policy(CognitiveState.ANALYSIS, _metrics(), b) == CognitiveState.BUDGET_EXHAUSTED


def test_runtime_reaches_a_terminal_state_and_counts_cycles():
    rt = ReasoningRuntime(ScriptedBackend(DIVERSE), budget=ReasoningBudget(max_cycles=8))
    result = rt.run("t")
    assert result.states_visited[0] == CognitiveState.INITIAL
    assert result.final_state in (CognitiveState.FINAL, CognitiveState.FAILED,
                                  CognitiveState.BUDGET_EXHAUSTED)
    assert rt.budget.cycles_used == len(result.cycles)
    assert len(rt.snapshots) == len(result.cycles)
    assert "Final state" in result.summary()


def test_runtime_stops_when_budget_is_exhausted():
    rt = ReasoningRuntime(ScriptedBackend(DIVERSE), budget=ReasoningBudget(max_cycles=1))
    result = rt.run("t")
    assert result.final_state == CognitiveState.BUDGET_EXHAUSTED
    assert not result.succeeded


def test_runtime_rejects_transitions_outside_the_table():
    rt = ReasoningRuntime(ScriptedBackend(DIVERSE),
                          transition_policy=lambda s, m, b: CognitiveState.FINAL)
    result = rt.run("t")  # INITIAL -> FINAL is not an allowed transition
    assert result.final_state == CognitiveState.FAILED
    assert result.failures[0].type == FailureType.INVALID_TRANSITION


def test_runtime_fork_runs_one_branch_per_mutation_set():
    rt = ReasoningRuntime(ScriptedBackend(DIVERSE), budget=ReasoningBudget(max_cycles=4, max_branches=4))
    branches = [[Mutation(type=MutationType.BAN, target=CognitiveMove.DEDUCTION)],
                [Mutation(type=MutationType.REQUIRE, target=CognitiveMove.ANALOGY)]]
    forks = rt.fork("t", branches)
    assert [f.branch_id for f in forks] == [0, 1]
    assert forks[1].mutations_applied == branches[1]
    assert rt.budget.branches_used == 2


# ---------------------------------------------------------------------------
# Mutations and replay edge cases
# ---------------------------------------------------------------------------

def test_ban_or_require_without_target_is_a_clear_error():
    import pytest

    from meta_reasoning import Mutation, MutationType

    for kind in (MutationType.BAN, MutationType.REQUIRE):
        with pytest.raises(ValueError, match="needs a target"):
            Mutation(type=kind).to_prompt_constraint()


def test_replay_diff_reports_frames_present_in_one_session_only():
    from meta_reasoning.replay import ReplayFrame, ReplaySession

    def frame(cycle: int, outcome: str) -> ReplayFrame:
        return ReplayFrame(cycle=cycle, moves=["deduction"], entropy=0.0, premature_closure=0.0,
                           strategy_repetition=0.0, constraint_violations=0, mutations=[],
                           outcome=outcome, content_preview="")

    short = ReplaySession(task="t", max_cycles=3, final_outcome="x", frames=[frame(1, "continued")])
    long = ReplaySession(task="t", max_cycles=3, final_outcome="x",
                         frames=[frame(1, "continued"), frame(2, "failed")])
    assert "Cycle 2: only in other (failed)" in short.diff(long)
    assert "Cycle 2: only in self (failed)" in long.diff(short)


def test_runtime_snapshot_with_an_empty_trace():
    from meta_reasoning import LedgerEntry, ReasoningRuntime, ReasoningTrace

    class Silent:
        def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
            return {"content": ""}

    runtime = ReasoningRuntime(backend=Silent())
    runtime.ledger.record(LedgerEntry(
        cycle=1, trace=ReasoningTrace(moves=[], depth=0, confidence_markers=0,
                                      abstraction_level="low"),
        metrics=_metrics(), mutations_applied=[], outcome="continued"))
    snap = runtime.snapshot()
    assert snap.output is not None and snap.output.content == ""
