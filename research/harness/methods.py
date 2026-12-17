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
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from meta_reasoning import CognitiveEngine, Substrate
from meta_reasoning.mutations import generate_mutations
from meta_reasoning.types import CognitiveMetrics, Mutation, MutationType

from .backends import Backend
from .datasets import Item
from .scoring import extract, task_prompt

COT_SYSTEM = "You are a careful problem solver. Think step by step before answering."


def _usage(resp: dict[str, Any] | None) -> dict[str, Any]:
    resp = resp or {}
    u = resp.get("usage", {})
    return {"tokens_in": int(u.get("input_tokens", 0)), "tokens_out": int(u.get("output_tokens", 0)),
            "latency_s": float(resp.get("latency_s", 0.0)), "cached": bool(resp.get("cached"))}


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
            {"role": "user", "content": task_prompt(item.question, item.kind)}]
    out = []
    for _ in range(k):
        r = backend.generate(msgs)
        out.append(Sample(extract(r.get("content", ""), item.kind), r.get("content", ""),
                          {"stop_reason": r.get("stop_reason"), **_usage(r)}))
    return out


def _json(item: Item, backend: Backend, k: int) -> list[Sample]:
    sub = Substrate(backend)
    out = []
    for _ in range(k):
        o = sub.generate(task=task_prompt(item.question, item.kind))
        out.append(Sample(extract(o.content, item.kind), o.content,
                          {"moves": [m.value for m in o.reasoning_trace.moves],
                           "parsed_json": o.raw is not None and o.content != o.raw.get("content"),
                           **_usage(o.raw)}))
    return out


def _engine(item: Item, backend: Backend, k: int, policy: object | None) -> list[Sample]:
    eng = CognitiveEngine(backend=backend, max_cycles=k, policy=policy)
    res = eng.run(task_prompt(item.question, item.kind))
    out = []
    for c in res.cycles:
        out.append(Sample(extract(c.output.content, item.kind), c.output.content, {
            "moves": [m.value for m in c.output.reasoning_trace.moves],
            "outcome": c.outcome,
            "entropy": c.metrics.entropy,
            "violations": c.metrics.constraint_violations,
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
    if method == "engine":
        return _engine(item, backend, k, policy=None)
    if method == "engine_nomut":
        return _engine(item, backend, k, policy=_NoMutations())
    if method.startswith("engine_minus:"):
        return _engine(item, backend, k, policy=_Without(MutationType(method.split(":", 1)[1])))
    raise ValueError(f"unknown method {method}")
