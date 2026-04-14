"""
Shared core for agent integrations.

Stateless, functional API surface. Every function takes explicit inputs,
returns serializable outputs, and has no hidden side effects.
All integrations (Claude, OpenClaw, Codex) call into this layer.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from meta_reasoning import (
    CognitiveEngine,
    CognitiveMetrics,
    CognitiveMove,
    EpistemicLedger,
    Mutation,
    MutationType,
    ReasoningTrace,
    StructuredOutput,
    assess_hallucination_risk,
    compute_metrics,
    fingerprint_from_result,
    record_session,
    ReplaySession,
    CognitiveCI,
    assert_min_entropy,
    assert_no_total_stall,
    assert_min_move_diversity,
    assert_max_closure,
    assert_max_stall_rate,
    strict_diversity_policy,
    adversarial_policy,
    ReasoningRuntime,
    ReasoningBudget,
    CognitiveState,
)
from meta_reasoning.substrate import LLMBackend


# ---------------------------------------------------------------------------
# Internal: mock backend for tool-level execution
# ---------------------------------------------------------------------------

class _PassthroughBackend:
    """Backend that wraps a pre-existing LLM callable."""
    def __init__(self, llm_fn):
        self._fn = llm_fn

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        return self._fn(messages)


class _MockBackend:
    """Deterministic mock for testing without an LLM."""
    def __init__(self, moves: list[str] | None = None):
        import random
        self._moves = moves or ["deduction", "deduction", "deduction"]

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        import json as _json
        resp = {
            "content": "mock response",
            "reasoning_trace": {
                "moves": self._moves,
                "depth": 3,
                "confidence_markers": 1,
                "abstraction_level": "medium",
            },
        }
        return {"content": _json.dumps(resp)}


# ---------------------------------------------------------------------------
# Tool 1: run_cognitive_loop
# ---------------------------------------------------------------------------

def tool_run_cognitive_loop(
    task: str,
    max_cycles: int = 5,
    policy: str | None = None,
    backend: LLMBackend | None = None,
) -> dict[str, Any]:
    """Execute the governed cognitive loop on a task. Returns structured result."""
    _backend = backend or _MockBackend()

    policy_obj = None
    if policy == "strict_diversity":
        policy_obj = strict_diversity_policy()
    elif policy == "adversarial":
        policy_obj = adversarial_policy()

    engine = CognitiveEngine(backend=_backend, max_cycles=max_cycles, policy=policy_obj)
    result = engine.run(task)

    cycles = []
    for cr in result.cycles:
        cycles.append({
            "cycle": cr.cycle,
            "outcome": cr.outcome,
            "content": cr.output.content,
            "moves": [m.value for m in cr.output.reasoning_trace.moves],
            "depth": cr.output.reasoning_trace.depth,
            "metrics": {
                "entropy": round(cr.metrics.entropy, 4),
                "strategy_repetition": round(cr.metrics.strategy_repetition, 4),
                "premature_closure": round(cr.metrics.premature_closure, 4),
                "constraint_violations": cr.metrics.constraint_violations,
                "dominant_move": cr.metrics.dominant_move.value if cr.metrics.dominant_move else None,
            },
        })

    return {
        "task": task,
        "final_outcome": result.final_outcome,
        "total_cycles": len(result.cycles),
        "cycles": cycles,
        "ledger_size": engine.ledger.size,
        "failure_count": len(engine.ledger.failures()),
    }


# ---------------------------------------------------------------------------
# Tool 2: analyze_metrics
# ---------------------------------------------------------------------------

def tool_analyze_metrics(
    moves: list[str],
    depth: int = 3,
    confidence_markers: int = 1,
    abstraction_level: str = "medium",
    active_bans: list[str] | None = None,
    active_requires: list[str] | None = None,
) -> dict[str, Any]:
    """Compute cognitive metrics for a single reasoning trace."""
    trace = ReasoningTrace(
        moves=[CognitiveMove(m) for m in moves],
        depth=depth,
        confidence_markers=confidence_markers,
        abstraction_level=abstraction_level,
    )
    mutations = []
    for b in (active_bans or []):
        mutations.append(Mutation(type=MutationType.BAN, target=CognitiveMove(b)))
    for r in (active_requires or []):
        mutations.append(Mutation(type=MutationType.REQUIRE, target=CognitiveMove(r)))

    metrics = compute_metrics(trace, [], mutations)
    return {
        "entropy": round(metrics.entropy, 4),
        "strategy_repetition": round(metrics.strategy_repetition, 4),
        "depth_without_novelty": metrics.depth_without_novelty,
        "constraint_violations": metrics.constraint_violations,
        "premature_closure": round(metrics.premature_closure, 4),
        "dominant_move": metrics.dominant_move.value if metrics.dominant_move else None,
    }


# ---------------------------------------------------------------------------
# Tool 3: assess_hallucination_risk
# ---------------------------------------------------------------------------

def tool_assess_hallucination(
    moves: list[str],
    depth: int,
    confidence_markers: int,
    entropy: float | None = None,
) -> dict[str, Any]:
    """Assess hallucination risk for a reasoning trace."""
    trace = ReasoningTrace(
        moves=[CognitiveMove(m) for m in moves],
        depth=depth,
        confidence_markers=confidence_markers,
        abstraction_level="medium",
    )
    metrics = compute_metrics(trace, [], [])
    risk = assess_hallucination_risk(metrics, confidence_markers, depth)
    return {
        "score": round(risk.score, 4),
        "triggers": risk.triggers,
        "preventive_mutations": [
            {"type": m.type.value, "target": m.target.value if m.target else None, "reason": m.reason}
            for m in risk.preventive_mutations
        ],
    }


# ---------------------------------------------------------------------------
# Tool 4: fingerprint_model
# ---------------------------------------------------------------------------

def tool_fingerprint(
    task: str,
    model_name: str = "target",
    max_cycles: int = 5,
    backend: LLMBackend | None = None,
) -> dict[str, Any]:
    """Generate a cognitive fingerprint for a model."""
    _backend = backend or _MockBackend()
    engine = CognitiveEngine(backend=_backend, max_cycles=max_cycles)
    result = engine.run(task)
    fp = fingerprint_from_result(model_name, result)
    return {
        "model_name": fp.model_name,
        "total_cycles": fp.total_cycles,
        "avg_entropy": round(fp.avg_entropy, 4),
        "avg_premature_closure": round(fp.avg_premature_closure, 4),
        "stall_rate": round(fp.stall_rate, 4),
        "dominant_moves": fp.dominant_moves,
        "collapse_points": fp.collapse_points,
        "move_distribution": {k: round(v, 4) for k, v in fp.move_distribution.items()},
    }


# ---------------------------------------------------------------------------
# Tool 5: query_failure_atlas
# ---------------------------------------------------------------------------

def tool_query_failures(
    task: str,
    max_cycles: int = 5,
    policy: str = "adversarial",
    max_entropy: float | None = None,
    backend: LLMBackend | None = None,
) -> dict[str, Any]:
    """Run a session and query the failure atlas."""
    _backend = backend or _MockBackend()
    policy_obj = adversarial_policy() if policy == "adversarial" else strict_diversity_policy()
    engine = CognitiveEngine(backend=_backend, max_cycles=max_cycles, policy=policy_obj, max_violations=1)
    engine.run(task)
    atlas = engine.ledger.failure_atlas()

    failures_by_reason = {k: len(v) for k, v in atlas.by_reason().items()}
    stall_mutations = [{"combo": c, "count": n} for c, n in atlas.stall_inducing_mutations()]

    filtered = atlas.query(max_entropy=max_entropy) if max_entropy is not None else []

    return {
        "total_failures": atlas.count,
        "by_reason": failures_by_reason,
        "stall_inducing_mutations": stall_mutations,
        "filtered_count": len(filtered),
    }


# ---------------------------------------------------------------------------
# Tool 6: replay_diff
# ---------------------------------------------------------------------------

def tool_replay_diff(session_a_json: str, session_b_json: str) -> dict[str, Any]:
    """Diff two serialized replay sessions."""
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fa:
        fa.write(session_a_json)
        path_a = fa.name
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as fb:
        fb.write(session_b_json)
        path_b = fb.name
    try:
        sa = ReplaySession.load(path_a)
        sb = ReplaySession.load(path_b)
        diffs = sa.diff(sb)
        return {"diffs": diffs, "sessions_match": len(diffs) == 0}
    finally:
        os.unlink(path_a)
        os.unlink(path_b)


# ---------------------------------------------------------------------------
# Tool 7: run_cognitive_ci
# ---------------------------------------------------------------------------

def tool_run_ci(
    task: str,
    max_cycles: int = 5,
    min_entropy: float = 1.0,
    max_closure: float = 0.8,
    min_move_diversity: int = 3,
    backend: LLMBackend | None = None,
) -> dict[str, Any]:
    """Run cognitive CI assertions against a model."""
    _backend = backend or _MockBackend()
    ci = CognitiveCI(backend=_backend, max_cycles=max_cycles)
    report = ci.run(task, [
        assert_min_entropy(min_entropy),
        assert_no_total_stall(),
        assert_min_move_diversity(min_move_diversity),
        assert_max_closure(max_closure),
    ])
    return {
        "passed": report.passed,
        "failed_count": report.failed_count,
        "assertions": [
            {"name": a.name, "passed": a.passed, "message": a.message}
            for a in report.assertions
        ],
    }


# ---------------------------------------------------------------------------
# Tool 8: run_reasoning_runtime
# ---------------------------------------------------------------------------

def tool_run_runtime(
    task: str,
    max_cycles: int = 8,
    max_branches: int = 4,
    max_depth: int = 10,
    max_tokens: int = 50000,
    policy: str | None = None,
    backend: LLMBackend | None = None,
) -> dict[str, Any]:
    """Execute the Reasoning Runtime — a full state-machine governed process."""
    _backend = backend or _MockBackend()
    budget = ReasoningBudget(
        max_cycles=max_cycles, max_branches=max_branches,
        max_depth=max_depth, max_tokens=max_tokens,
    )
    policy_obj = None
    if policy == "strict_diversity":
        policy_obj = strict_diversity_policy()
    elif policy == "adversarial":
        policy_obj = adversarial_policy()

    rt = ReasoningRuntime(backend=_backend, budget=budget, policy=policy_obj)
    result = rt.run(task)

    return {
        "task": task,
        "final_state": result.final_state.value,
        "succeeded": result.succeeded,
        "states_visited": [s.value for s in result.states_visited],
        "total_cycles": len(result.cycles),
        "cycles": result.cycles,
        "failures": [
            {"type": f.type.value, "state": f.state.value, "message": f.message, "cycle": f.cycle}
            for f in result.failures
        ],
        "budget": result.budget.remaining,
        "budget_summary": result.budget.summary(),
    }


# ---------------------------------------------------------------------------
# Enumeration: all available tools
# ---------------------------------------------------------------------------

TOOLS = {
    "run_cognitive_loop": tool_run_cognitive_loop,
    "analyze_metrics": tool_analyze_metrics,
    "assess_hallucination": tool_assess_hallucination,
    "fingerprint_model": tool_fingerprint,
    "query_failures": tool_query_failures,
    "replay_diff": tool_replay_diff,
    "run_cognitive_ci": tool_run_ci,
    "run_runtime": tool_run_runtime,
}
