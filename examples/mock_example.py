"""
Example: governed cognitive loop with a mock LLM backend.

Run with: python -m examples.mock_example
No API key needed — demonstrates the full architecture.
"""

import json
import random
from typing import Any

from meta_reasoning import (
    CognitiveEngine,
    CognitiveMove,
)


class MockLLMBackend:
    """Simulates an LLM that produces structured reasoning output.
    Deliberately biased toward deduction to trigger controller mutations."""

    def __init__(self) -> None:
        self._call_count = 0

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        self._call_count += 1
        constraints_text = messages[-1]["content"] if messages else ""

        # Parse which moves are banned/required from constraints
        banned = set()
        required = set()
        for move in CognitiveMove:
            if f"MUST NOT use {move.value}" in constraints_text:
                banned.add(move)
            if f"MUST include at least one {move.value}" in constraints_text:
                required.add(move)

        # Build moves respecting constraints
        available = [m for m in CognitiveMove if m not in banned]
        moves = list(required & set(available))

        # Fill remaining with bias toward deduction (simulating a "lazy" model)
        while len(moves) < 3:
            if CognitiveMove.DEDUCTION in available and random.random() < 0.6:
                moves.append(CognitiveMove.DEDUCTION)
            else:
                moves.append(random.choice(available))

        response = {
            "content": f"Mock response #{self._call_count} (constraints: {len(banned)} bans, {len(required)} requires)",
            "reasoning_trace": {
                "moves": [m.value for m in moves],
                "depth": random.randint(1, 5),
                "confidence_markers": random.randint(0, 3),
                "abstraction_level": random.choice(["low", "medium", "high"]),
            },
        }
        return {"content": json.dumps(response)}


def main() -> None:
    engine = CognitiveEngine(backend=MockLLMBackend(), max_cycles=6)
    result = engine.run("Explain why consciousness cannot be reduced to computation.")

    print("=" * 60)
    print("META-REASONING — Governed Cognitive Loop")
    print("=" * 60)

    for cr in result.cycles:
        moves = ", ".join(m.value for m in cr.output.reasoning_trace.moves)
        mutations = ", ".join(
            m.to_prompt_constraint()[:50] for m in engine.controller.ledger.entries[cr.cycle - 1].mutations_applied
        ) or "(none)"
        print(f"\n--- Cycle {cr.cycle} [{cr.outcome}] ---")
        print(f"  Moves:      {moves}")
        print(f"  Entropy:    {cr.metrics.entropy:.2f}")
        print(f"  Repetition: {cr.metrics.strategy_repetition:.2f}")
        print(f"  Closure:    {cr.metrics.premature_closure:.2f}")
        print(f"  Violations: {cr.metrics.constraint_violations}")
        print(f"  Mutations:  {mutations}")

    print(f"\n{'=' * 60}")
    print(f"Final outcome: {result.final_outcome}")
    print(f"Total cycles:  {len(result.cycles)}")
    print(f"Failures:      {len(engine.ledger.failures())}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
