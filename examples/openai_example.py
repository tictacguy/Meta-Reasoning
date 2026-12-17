"""
Example: governed cognitive loop with OpenAI GPT.

Needs the optional dependency: pip install "meta-reasoning[openai]"
Run with: OPENAI_API_KEY=<your-key> python -m examples.openai_example
"""

import os
from typing import Any

from openai import OpenAI

from meta_reasoning import CognitiveEngine


class OpenAIBackend:
    """OpenAI-compatible LLM backend."""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self._model = model

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,  # type: ignore[arg-type]
            temperature=0.7,
            response_format={"type": "json_object"},
        )
        return {"content": response.choices[0].message.content}


def main() -> None:
    backend = OpenAIBackend(model=os.environ.get("MODEL", "gpt-4o-mini"))
    engine = CognitiveEngine(backend=backend, max_cycles=5)

    task = "Is free will compatible with a deterministic universe? Explore the tension."
    print(f"Task: {task}\n")

    result = engine.run(task)

    for cr in result.cycles:
        moves = ", ".join(m.value for m in cr.output.reasoning_trace.moves)
        print(f"--- Cycle {cr.cycle} [{cr.outcome}] ---")
        print(f"  Content:  {cr.output.content[:120]}...")
        print(f"  Moves:    {moves}")
        print(f"  Entropy:  {cr.metrics.entropy:.2f}")
        print(f"  Closure:  {cr.metrics.premature_closure:.2f}")
        print()

    print(f"Final outcome: {result.final_outcome}")

    # Save ledger for analysis
    engine.ledger.save("ledger_output.json")
    print("Ledger saved to ledger_output.json")


if __name__ == "__main__":
    main()
