"""
Codex Integration for Meta-Reasoning SDK.

Typed, explicit API optimized for code-generation workflows.
Codex can generate correct tool calls by reading these type definitions.
No runtime magic. No reflection. Every contract is visible in the types.

Usage:
    from integrations.codex.api import MetaReasoningAPI
    api = MetaReasoningAPI()
    result = api.run_cognitive_loop(RunCognitiveLoopInput(task="Your task"))
"""

from __future__ import annotations

import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import (
    tool_analyze_metrics,
    tool_assess_hallucination,
    tool_fingerprint,
    tool_query_failures,
    tool_replay_diff,
    tool_run_ci,
    tool_run_cognitive_loop,
    tool_run_runtime,
)
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Input types: what Codex sees when generating code
# ---------------------------------------------------------------------------

class RunCognitiveLoopInput(BaseModel):
    """Input for running a governed cognitive loop."""
    task: str = Field(description="The reasoning task to execute.")
    max_cycles: int = Field(default=5, ge=1, le=20, description="Maximum cognitive cycles.")
    policy: str | None = Field(default=None, description="'strict_diversity' or 'adversarial'. None for default.")


class AnalyzeMetricsInput(BaseModel):
    """Input for computing cognitive metrics on a trace."""
    moves: list[str] = Field(description="Cognitive moves: assumption, deduction, induction, abduction, analogy, contradiction, enumeration, compression, narrative_simulation.")
    depth: int = Field(default=3, ge=0, description="Reasoning chain depth.")
    confidence_markers: int = Field(default=1, ge=0, description="Count of certainty signals.")
    active_bans: list[str] | None = Field(default=None, description="Currently banned moves.")
    active_requires: list[str] | None = Field(default=None, description="Currently required moves.")


class AssessHallucinationInput(BaseModel):
    """Input for hallucination risk assessment."""
    moves: list[str] = Field(description="Cognitive moves in the trace.")
    depth: int = Field(description="Reasoning chain depth.")
    confidence_markers: int = Field(description="Number of certainty signals.")


class FingerprintInput(BaseModel):
    """Input for cognitive fingerprinting."""
    task: str = Field(description="Task to use for fingerprinting.")
    model_name: str = Field(default="target", description="Label for the model.")
    max_cycles: int = Field(default=5, ge=1, le=20)


class QueryFailuresInput(BaseModel):
    """Input for failure atlas query."""
    task: str = Field(description="Task to stress-test.")
    max_cycles: int = Field(default=5, ge=1, le=20)
    policy: str = Field(default="adversarial", description="'adversarial' or 'strict_diversity'.")
    max_entropy: float | None = Field(default=None, description="Filter failures by max entropy.")


class ReplayDiffInput(BaseModel):
    """Input for session diff."""
    session_a_json: str = Field(description="JSON string of first session.")
    session_b_json: str = Field(description="JSON string of second session.")


class RunCIInput(BaseModel):
    """Input for cognitive CI assertions."""
    task: str = Field(description="Task to test.")
    max_cycles: int = Field(default=5, ge=1, le=20)
    min_entropy: float = Field(default=1.0, ge=0, description="Minimum acceptable entropy.")
    max_closure: float = Field(default=0.8, ge=0, le=1, description="Maximum acceptable premature closure.")
    min_move_diversity: int = Field(default=3, ge=1, description="Minimum unique move types.")


class RunRuntimeInput(BaseModel):
    """Input for the Reasoning Runtime."""
    task: str = Field(description="The reasoning task.")
    max_cycles: int = Field(default=8, ge=1, le=20)
    max_branches: int = Field(default=4, ge=0, le=10, description="Maximum cognitive forks.")
    max_depth: int = Field(default=10, ge=1)
    max_tokens: int = Field(default=50000, ge=1000)
    policy: str | None = Field(default=None, description="'strict_diversity' or 'adversarial'.")


# ---------------------------------------------------------------------------
# Output types: what Codex sees when reading results
# ---------------------------------------------------------------------------

class CycleMetrics(BaseModel):
    entropy: float
    strategy_repetition: float
    premature_closure: float
    constraint_violations: int
    dominant_move: str | None


class CycleOutput(BaseModel):
    cycle: int
    outcome: str
    content: str
    moves: list[str]
    depth: int
    metrics: CycleMetrics


class CognitiveLoopResult(BaseModel):
    task: str
    final_outcome: str
    total_cycles: int
    cycles: list[CycleOutput]
    ledger_size: int
    failure_count: int


class MetricsResult(BaseModel):
    entropy: float
    strategy_repetition: float
    depth_without_novelty: int
    constraint_violations: int
    premature_closure: float
    dominant_move: str | None


class PreventiveMutation(BaseModel):
    type: str
    target: str | None
    reason: str


class HallucinationResult(BaseModel):
    score: float
    triggers: list[str]
    preventive_mutations: list[PreventiveMutation]


class FingerprintResult(BaseModel):
    model_name: str
    total_cycles: int
    avg_entropy: float
    avg_premature_closure: float
    stall_rate: float
    dominant_moves: list[str]
    collapse_points: list[int]
    move_distribution: dict[str, float]


class FailureQueryResult(BaseModel):
    total_failures: int
    by_reason: dict[str, int]
    stall_inducing_mutations: list[dict[str, Any]]
    filtered_count: int


class ReplayDiffResult(BaseModel):
    diffs: list[str]
    sessions_match: bool


class CIAssertionResult(BaseModel):
    name: str
    passed: bool
    message: str


class RuntimeFailureOutput(BaseModel):
    type: str
    state: str
    message: str
    cycle: int


class RuntimeResultOutput(BaseModel):
    task: str
    final_state: str
    succeeded: bool
    states_visited: list[str]
    total_cycles: int
    cycles: list[dict[str, Any]]
    failures: list[RuntimeFailureOutput]
    budget: dict[str, int]
    budget_summary: str


class CIResult(BaseModel):
    passed: bool
    failed_count: int
    assertions: list[CIAssertionResult]


# ---------------------------------------------------------------------------
# API class: the single entry point for Codex
# ---------------------------------------------------------------------------

class MetaReasoningAPI:
    """Typed, explicit API for Meta-Reasoning SDK.
    Every method takes a typed input and returns a typed output.
    No hidden state. No side effects beyond what's documented."""

    def run_cognitive_loop(self, input: RunCognitiveLoopInput) -> CognitiveLoopResult:
        """Execute a governed cognitive loop. Returns structured cycle-by-cycle results."""
        raw = tool_run_cognitive_loop(task=input.task, max_cycles=input.max_cycles, policy=input.policy)
        return CognitiveLoopResult(**raw)

    def analyze_metrics(self, input: AnalyzeMetricsInput) -> MetricsResult:
        """Compute cognitive metrics for a reasoning trace."""
        raw = tool_analyze_metrics(
            moves=input.moves, depth=input.depth, confidence_markers=input.confidence_markers,
            active_bans=input.active_bans, active_requires=input.active_requires,
        )
        return MetricsResult(**raw)

    def assess_hallucination(self, input: AssessHallucinationInput) -> HallucinationResult:
        """Assess hallucination risk based on cognitive patterns."""
        raw = tool_assess_hallucination(moves=input.moves, depth=input.depth, confidence_markers=input.confidence_markers)
        return HallucinationResult(**raw)

    def fingerprint_model(self, input: FingerprintInput) -> FingerprintResult:
        """Generate a cognitive fingerprint for a model."""
        raw = tool_fingerprint(task=input.task, model_name=input.model_name, max_cycles=input.max_cycles)
        return FingerprintResult(**raw)

    def query_failures(self, input: QueryFailuresInput) -> FailureQueryResult:
        """Query the failure atlas after a stress-test session."""
        raw = tool_query_failures(task=input.task, max_cycles=input.max_cycles, policy=input.policy, max_entropy=input.max_entropy)
        return FailureQueryResult(**raw)

    def replay_diff(self, input: ReplayDiffInput) -> ReplayDiffResult:
        """Diff two serialized reasoning sessions."""
        raw = tool_replay_diff(session_a_json=input.session_a_json, session_b_json=input.session_b_json)
        return ReplayDiffResult(**raw)

    def run_runtime(self, input: RunRuntimeInput) -> RuntimeResultOutput:
        """Execute the Reasoning Runtime (state-machine governed reasoning)."""
        raw = tool_run_runtime(
            task=input.task, max_cycles=input.max_cycles, max_branches=input.max_branches,
            max_depth=input.max_depth, max_tokens=input.max_tokens, policy=input.policy,
        )
        return RuntimeResultOutput(**raw)

    def run_cognitive_ci(self, input: RunCIInput) -> CIResult:
        """Run cognitive CI assertions."""
        raw = tool_run_ci(task=input.task, max_cycles=input.max_cycles, min_entropy=input.min_entropy,
                          max_closure=input.max_closure, min_move_diversity=input.min_move_diversity)
        return CIResult(**raw)
