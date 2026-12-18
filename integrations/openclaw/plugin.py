"""
OpenClaw Plugin for Meta-Reasoning SDK.

Declarative capability exposure for task-executing agents.
OpenClaw can discover actions dynamically, understand cost/latency/risk,
and chain actions autonomously.

Usage:
    from integrations.openclaw.plugin import MetaReasoningPlugin
    plugin = MetaReasoningPlugin()
    plugin.discover()          # What can I do?
    plugin.inspect("analyze_metrics")  # What happens if this fails?
    plugin.execute("analyze_metrics", {"moves": ["deduction", "analogy"]})
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import TOOLS


class MetaReasoningPlugin:
    """OpenClaw-native plugin. Declarative, introspectable, chainable."""

    def __init__(self) -> None:
        cap_path = Path(__file__).parent / "capabilities.json"
        self._manifest = json.loads(cap_path.read_text())
        self._capabilities = {c["id"]: c for c in self._manifest["capabilities"]}

    @property
    def name(self) -> str:
        return self._manifest["plugin"]

    @property
    def version(self) -> str:
        return self._manifest["version"]

    # -------------------------------------------------------------------
    # Discovery: "What can I do?"
    # -------------------------------------------------------------------

    def discover(self) -> list[dict[str, Any]]:
        """Return all available capabilities with metadata."""
        return [
            {
                "id": c["id"],
                "name": c["name"],
                "category": c["category"],
                "cost": c["cost"],
                "latency": c["latency"],
                "risk": c["risk"],
                "idempotent": c["idempotent"],
                "description": c["description"],
            }
            for c in self._manifest["capabilities"]
        ]

    def discover_by_category(self, category: str) -> list[dict[str, Any]]:
        """Filter capabilities by category (reasoning, analysis, safety, evaluation, debugging, testing)."""
        return [c for c in self.discover() if c["category"] == category]

    def discover_safe(self) -> list[dict[str, Any]]:
        """Return only capabilities with no side effects and no risk."""
        return [c for c in self.discover() if c["risk"] == "none" and not self._capabilities[c["id"]].get("side_effects")]

    # -------------------------------------------------------------------
    # Introspection: "What happens if this fails?"
    # -------------------------------------------------------------------

    def inspect(self, capability_id: str) -> dict[str, Any]:
        """Full introspection of a single capability."""
        if capability_id not in self._capabilities:
            return {"error": f"Unknown capability: {capability_id}", "available": list(self._capabilities.keys())}
        cap = self._capabilities[capability_id]
        return {
            "id": cap["id"],
            "name": cap["name"],
            "description": cap["description"],
            "input_schema": cap["input"],
            "output_schema": cap["output"],
            "failure_modes": cap["failure_modes"],
            "side_effects": cap["side_effects"],
            "cost": cap["cost"],
            "latency": cap["latency"],
            "risk": cap["risk"],
            "idempotent": cap["idempotent"],
        }

    def input_schema(self, capability_id: str) -> dict[str, Any]:
        """Return just the input schema for a capability."""
        return self._capabilities[capability_id]["input"]

    def failure_modes(self, capability_id: str) -> list[dict[str, Any]]:
        """Return failure modes for a capability."""
        return self._capabilities[capability_id]["failure_modes"]

    # -------------------------------------------------------------------
    # Execution
    # -------------------------------------------------------------------

    def execute(self, capability_id: str, params: dict[str, Any]) -> dict[str, Any]:
        """Execute a capability. Returns structured result or error."""
        if capability_id not in TOOLS:
            return {"error": f"Unknown capability: {capability_id}", "available": list(TOOLS.keys())}
        try:
            result = TOOLS[capability_id](**params)
            return {"status": "success", "capability": capability_id, "result": result}
        except Exception as e:  # noqa: BLE001 (any capability failure is reported to the caller)
            return {
                "status": "error",
                "capability": capability_id,
                "error": str(e),
                "error_type": type(e).__name__,
                "recovery": self._suggest_recovery(capability_id, e),
            }

    def _suggest_recovery(self, capability_id: str, error: Exception) -> str | None:
        """Suggest recovery action based on failure mode."""
        modes = self.failure_modes(capability_id)
        for mode in modes:
            if mode["severity"] == "error":
                return f"Check input validity. Expected failure: {mode['condition']}"
        return None

    # -------------------------------------------------------------------
    # Chaining support
    # -------------------------------------------------------------------

    def plan_chain(self, goal: str) -> list[dict[str, Any]]:
        """Suggest a capability chain for a high-level goal.
        OpenClaw can override this with its own planner."""
        chains = {
            "evaluate_model": [
                {"step": 1, "capability": "run_cognitive_loop", "reason": "Generate cognitive trajectory"},
                {"step": 2, "capability": "fingerprint_model", "reason": "Build behavioral profile"},
                {"step": 3, "capability": "query_failures", "reason": "Map failure patterns"},
            ],
            "check_hallucination": [
                {"step": 1, "capability": "run_cognitive_loop", "reason": "Generate reasoning trace"},
                {"step": 2, "capability": "assess_hallucination", "reason": "Score risk per cycle"},
            ],
            "regression_test": [
                {"step": 1, "capability": "run_cognitive_ci", "reason": "Run cognitive assertions"},
            ],
        }
        for key, chain in chains.items():
            if key in goal.lower().replace(" ", "_"):
                return chain
        return [{"step": 1, "capability": "run_cognitive_loop", "reason": "Default: run governed loop"}]
