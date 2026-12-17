"""Methods under comparison.

Every method returns the ordered list of per-sample answers it produced, so the runner can
score several aggregation rules (last answer, majority vote, early stopping) from one run.
Truncating that list reproduces exactly what a method with a smaller budget would have seen,
because sample i never depends on samples after i.

- cot:        free-form step-by-step answer, k independent samples (k=1 is the plain baseline,
              majority vote over k is self-consistency).
- json:       the library's structured JSON protocol (Substrate), no controller, k independent
              samples. Isolates the cost of the output format.
- engine:     the unmodified CognitiveEngine for k cycles (mutations + ledger feedback).
- engine_nomut: CognitiveEngine with an empty policy: ledger feedback only, no mutations.
- engine_minus:<TYPE>: CognitiveEngine with one mutation type removed (ablation).
- portfolio:  k free-form samples, each told to use a different approach (parallel strategy
              diversity instead of sequential bans), aggregated by vote.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from meta_reasoning import CognitiveEngine, Substrate
from meta_reasoning.mutations import generate_mutations
from meta_reasoning.types import CognitiveMetrics, CognitiveMove, Mutation, MutationType

from .backends import Backend
from .datasets import Item
from .scoring import extract, task_prompt

COT_SYSTEM = "You are a careful problem solver. Think step by step before answering."


def _usage(resp: dict[str, Any] | None) -> dict[str, Any]:
    resp = resp or {}
    u = resp.get("usage", {})
    return {"tokens_in": int(u.get("input_tokens", 0)), "tokens_out": int(u.get("output_tokens", 0)),
            "latency_s": float(resp.get("latency_s", 0.0)), "cached": bool(resp.get("cached"))}


VALID_MOVES = {m.value for m in CognitiveMove}


def _protocol(resp: dict[str, Any] | None) -> dict[str, Any]:
    """How well a raw response follows the JSON protocol, judged on the raw text."""
    text = (resp or {}).get("content", "") or ""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"json_ok": False, "trace_ok": False, "labels": [], "invalid_labels": 0}
    trace = data.get("reasoning_trace") if isinstance(data, dict) else None
    moves = trace.get("moves", []) if isinstance(trace, dict) else []
    moves = [m for m in moves if isinstance(m, str)] if isinstance(moves, list) else []
    return {"json_ok": isinstance(data, dict), "trace_ok": isinstance(trace, dict),
            "labels": moves, "invalid_labels": sum(m not in VALID_MOVES for m in moves)}


@dataclass
class Sample:
    answer: str | None
    raw: str
    meta: dict[str, Any]


class _NoMutations:
    def evaluate(self, metrics: CognitiveMetrics, cycle: int) -> list[Mutation]:
        return []


class _Without:
    def __init__(self, excluded: MutationType) -> None:
        self.excluded = excluded

    def evaluate(self, metrics: CognitiveMetrics, cycle: int) -> list[Mutation]:
        return [m for m in generate_mutations(metrics, cycle) if m.type != self.excluded]


def _cot(item: Item, backend: Backend, k: int) -> list[Sample]:
    msgs = [{"role": "system", "content": COT_SYSTEM},
            {"role": "user", "content": task_prompt(item.question, item.kind, item.meta.get("hint"))}]
    out = []
    for _ in range(k):
        r = backend.generate(msgs)
        out.append(Sample(extract(r.get("content", ""), item.kind), r.get("content", ""),
                          {"stop_reason": r.get("stop_reason"), **_usage(r)}))
    return out


# H5: one approach per sample, in a fixed order, free-form output. Sample i uses STRATEGIES[i % 6],
# so a prefix of length j is exactly the portfolio of the first j strategies.
STRATEGIES = (
    "Work forward from the given facts, one deduction at a time.",
    "First list the quantities, cases or objects involved, then work through them systematically.",
    "Work backwards from what is asked: decide what you would need to know, then find it.",
    "First estimate the answer roughly, then compute it exactly and check it against the estimate.",
    "First restate the problem in your own words and write down any hidden assumptions, then solve it.",
    "Solve it, then check your result against every condition in the problem and fix any contradiction.",
)


def _portfolio(item: Item, backend: Backend, k: int) -> list[Sample]:
    out = []
    for i in range(k):
        msgs = [{"role": "system", "content": f"{COT_SYSTEM} Approach: {STRATEGIES[i % len(STRATEGIES)]}"},
                {"role": "user", "content": task_prompt(item.question, item.kind, item.meta.get("hint"))}]
        r = backend.generate(msgs)
        out.append(Sample(extract(r.get("content", ""), item.kind), r.get("content", ""),
                          {"stop_reason": r.get("stop_reason"), "strategy": i % len(STRATEGIES), **_usage(r)}))
    return out


def _json(item: Item, backend: Backend, k: int) -> list[Sample]:
    sub = Substrate(backend)
    out = []
    for _ in range(k):
        o = sub.generate(task=task_prompt(item.question, item.kind, item.meta.get("hint")))
        out.append(Sample(extract(o.content, item.kind), o.content,
                          {"moves": [m.value for m in o.reasoning_trace.moves],
                           "stop_reason": (o.raw or {}).get("stop_reason"),
                           **_protocol(o.raw), **_usage(o.raw)}))
    return out


def _engine(item: Item, backend: Backend, k: int, policy: object | None) -> list[Sample]:
    eng = CognitiveEngine(backend=backend, max_cycles=k, policy=policy)
    res = eng.run(task_prompt(item.question, item.kind, item.meta.get("hint")))
    out = []
    for c in res.cycles:
        out.append(Sample(extract(c.output.content, item.kind), c.output.content, {
            "moves": [m.value for m in c.output.reasoning_trace.moves],
            "outcome": c.outcome,
            "entropy": c.metrics.entropy,
            "violations": c.metrics.constraint_violations,
            "stop_reason": (c.output.raw or {}).get("stop_reason"),
            **_protocol(c.output.raw),
            **_usage(c.output.raw),
        }))
    # Record which mutations were active in each cycle (from the ledger).
    for s, e in zip(out, eng.ledger.entries):
        s.meta["mutations"] = [m.type.value for m in e.mutations_applied]
    if out:
        out[-1].meta["final_outcome"] = res.final_outcome
    return out


def run_method(method: str, item: Item, backend: Backend, k: int) -> list[Sample]:
    if method == "cot":
        return _cot(item, backend, k)
    if method == "json":
        return _json(item, backend, k)
    if method == "portfolio":
        return _portfolio(item, backend, k)
    if method == "engine":
        return _engine(item, backend, k, policy=None)
    if method == "engine_nomut":
        return _engine(item, backend, k, policy=_NoMutations())
    if method.startswith("engine_minus:"):
        return _engine(item, backend, k, policy=_Without(MutationType(method.split(":", 1)[1])))
    raise ValueError(f"unknown method {method}")
