"""Aggregation rules and statistics.

An aggregation rule turns the ordered samples of one item into (answer, samples used).
Votes group answers by equivalence (math-verify for MATH, canonical strings otherwise).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

from .scoring import is_correct, normalize


def _same(a: str, b: str, kind: str) -> bool:
    if kind == "math":
        return a == b or is_correct(a, b, "math")
    return normalize(a, kind) == normalize(b, kind)


def clusters(answers: Sequence[str | None], kind: str) -> list[tuple[str, int, int]]:
    """Group answers by equivalence. Returns (representative, count, first index), by first index."""
    out: list[list[Any]] = []
    for i, a in enumerate(answers):
        if a is None:
            continue
        for c in out:
            if _same(c[0], a, kind):
                c[1] += 1
                break
        else:
            out.append([a, 1, i])
    return [tuple(c) for c in out]  # type: ignore[misc]


def vote(answers: Sequence[str | None], kind: str) -> tuple[str | None, float]:
    """Majority vote, ties broken by the earliest answer. Returns (answer, vote share)."""
    cs = clusters(answers, kind)
    if not cs:
        return None, 0.0
    best = max(cs, key=lambda c: (c[1], -c[2]))
    return best[0], best[1] / len(answers)


def rule_first(answers, kind):
    return (answers[0] if answers else None), min(1, len(answers))


def rule_last(answers, kind):
    return (answers[-1] if answers else None), len(answers)


def rule_vote(j: int) -> Callable:
    def f(answers, kind):
        a = list(answers[:j])
        return vote(a, kind)[0], len(a)
    return f


def rule_stop(m: int, cap: int) -> Callable:
    """Draw samples until some answer has m votes or the cap is reached, then vote."""
    def f(answers, kind):
        seen: list[str | None] = []
        for a in answers[:cap]:
            seen.append(a)
            if any(c[1] >= m for c in clusters(seen, kind)):
                break
        return vote(seen, kind)[0], len(seen)
    return f


def mean_std(xs: Sequence[float]) -> tuple[float, float]:
    if not xs:
        return float("nan"), float("nan")
    mu = sum(xs) / len(xs)
    if len(xs) < 2:
        return mu, 0.0
    return mu, math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], iters: int = 10000,
                     seed: int = 0) -> tuple[float, float, float]:
    """Mean of (a - b) over items and its 95% bootstrap interval. a and b are paired by item."""
    assert len(a) == len(b) and a
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(d)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(d) / n, boots[int(0.025 * iters)], boots[int(0.975 * iters) - 1]


def ece(conf: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    n = len(conf)
    if n == 0:
        return float("nan")
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if (lo < c <= hi) or (b == 0 and c == 0)]
        if idx:
            acc = sum(correct[i] for i in idx) / len(idx)
            avg = sum(conf[i] for i in idx) / len(idx)
            total += len(idx) / n * abs(acc - avg)
    return total
