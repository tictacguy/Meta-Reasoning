"""
Claude Code Integration for Meta-Reasoning SDK.

Exposes Meta-Reasoning as native Claude tools with strict JSON schemas.
Claude can plan multi-step executions, call tools sequentially,
and reason over structured tool outputs.

Usage:
    from integrations.claude.tools import CLAUDE_TOOLS, execute_tool
    # Pass CLAUDE_TOOLS to Claude as tool definitions
    # Call execute_tool(name, args) to handle tool_use blocks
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

# ---------------------------------------------------------------------------
# Tool definitions in Claude's native format
# ---------------------------------------------------------------------------

CLAUDE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "run_cognitive_loop",
        "description": (
            "Execute a governed cognitive reasoning loop on a task. "
            "The loop runs an LLM through multiple cycles where a semantically-blind controller "
            "observes the form of reasoning (not content), computes metrics like entropy and "
            "premature closure, and applies mutation operators (BAN, REQUIRE, COMPRESS, INVERT) "
            "to force the model into unexplored cognitive trajectories. "
            "Returns structured cycle-by-cycle results with metrics, moves, and outcomes. "
            "Use this as the primary entry point for governed reasoning."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The reasoning task to execute through the governed loop."
                },
                "max_cycles": {
                    "type": "integer",
                    "description": "Maximum number of cognitive cycles. Each cycle generates, observes, mutates. Default 5.",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 20
                },
                "policy": {
                    "type": "string",
                    "enum": ["strict_diversity", "adversarial"],
                    "description": "Cognitive governance policy. 'strict_diversity' bans dominant moves and forces novelty. 'adversarial' makes the task progressively harder. Omit for default behavior."
                }
            },
            "required": ["task"]
        }
    },
    {
        "name": "analyze_metrics",
        "description": (
            "Compute cognitive metrics for a single reasoning trace. "
            "Takes a list of cognitive moves and returns entropy (diversity), "
            "strategy repetition, depth without novelty, constraint violations, "
            "premature closure score, and dominant move. "
            "Use this to evaluate the cognitive quality of any reasoning output "
            "without running a full loop. Metrics are semantically blind: they "
            "measure form, not correctness."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "moves": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["assumption", "deduction", "induction", "abduction",
                                 "analogy", "contradiction", "enumeration", "compression",
                                 "narrative_simulation"]
                    },
                    "description": "List of cognitive moves in the reasoning trace."
                },
                "depth": {
                    "type": "integer",
                    "description": "Nesting depth of the reasoning chain.",
                    "default": 3
                },
                "confidence_markers": {
                    "type": "integer",
                    "description": "Count of certainty/hedging signals in the output.",
                    "default": 1
                },
                "active_bans": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Moves currently banned by the controller."
                },
                "active_requires": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Moves currently required by the controller."
                }
            },
            "required": ["moves"]
        }
    },
    {
        "name": "assess_hallucination",
        "description": (
            "Assess hallucination risk for a reasoning trace based on cognitive patterns. "
            "Detects: high confidence with low depth (asserting without reasoning), "
            "single-strategy dominance (no cross-validation), premature closure, "
            "and depth without novelty. Returns a risk score (0.0-1.0), "
            "triggered patterns, and preventive mutations that should be applied "
            "before the next generation cycle. This is governance, not fact-checking."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "moves": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Cognitive moves in the trace."
                },
                "depth": {
                    "type": "integer",
                    "description": "Reasoning chain depth."
                },
                "confidence_markers": {
                    "type": "integer",
                    "description": "Number of certainty signals."
                }
            },
            "required": ["moves", "depth", "confidence_markers"]
        }
    },
    {
        "name": "fingerprint_model",
        "description": (
            "Generate a cognitive fingerprint for a model by running it through "
            "a governed loop and analyzing its behavioral signature. "
            "Returns: preferred moves, stall rate, collapse points, entropy profile, "
            "and full move distribution. Use this to compare models, select backends, "
            "or audit cognitive behavior."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Task to use for fingerprinting."
                },
                "model_name": {
                    "type": "string",
                    "description": "Label for the model being fingerprinted.",
                    "default": "target"
                },
                "max_cycles": {
                    "type": "integer",
                    "description": "Number of cycles to run.",
                    "default": 5
                }
            },
            "required": ["task"]
        }
    },
    {
        "name": "query_failures",
        "description": (
            "Run a session under adversarial conditions and query the failure atlas. "
            "Returns failures grouped by reason, stall-inducing mutation combinations, "
            "and optionally filters by entropy threshold. "
            "Use this to understand where and why a model's reasoning collapses."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Task to stress-test."
                },
                "max_cycles": {
                    "type": "integer",
                    "default": 5
                },
                "policy": {
                    "type": "string",
                    "enum": ["adversarial", "strict_diversity"],
                    "default": "adversarial"
                },
                "max_entropy": {
                    "type": "number",
                    "description": "Filter failures to those with entropy at or below this value."
                }
            },
            "required": ["task"]
        }
    },
    {
        "name": "replay_diff",
        "description": (
            "Compare two serialized reasoning sessions frame-by-frame. "
            "Returns a list of differences in moves, outcomes, and metrics. "
            "Use this to detect cognitive regressions between model versions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "session_a_json": {
                    "type": "string",
                    "description": "JSON string of the first replay session."
                },
                "session_b_json": {
                    "type": "string",
                    "description": "JSON string of the second replay session."
                }
            },
            "required": ["session_a_json", "session_b_json"]
        }
    },
    {
        "name": "run_cognitive_ci",
        "description": (
            "Run automated cognitive regression tests. "
            "Asserts minimum entropy, no total stall, minimum move diversity, "
            "and maximum premature closure. Returns pass/fail for each assertion. "
            "Designed to run in CI pipelines; fails if cognitive behavior regresses."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Task to test."
                },
                "max_cycles": {"type": "integer", "default": 5},
                "min_entropy": {"type": "number", "default": 1.0},
                "max_closure": {"type": "number", "default": 0.8},
                "min_move_diversity": {"type": "integer", "default": 3}
            },
            "required": ["task"]
        }
    }
]

CLAUDE_TOOLS.append({
    "name": "run_runtime",
    "description": (
        "Execute the Reasoning Runtime, a full state-machine governed reasoning process. "
        "Unlike run_cognitive_loop (which is a flat cycle), the runtime enforces explicit "
        "cognitive states (INITIAL → ANALYSIS → HYPOTHESIS → VALIDATION → REFLECTION → FINAL) "
        "with typed transitions driven by metrics, not text. Supports budget management "
        "(token/branch/depth limits), forking (deterministic cognitive branching), and "
        "typed failures. The model does not choose to reflect; the runtime forces it. "
        "Use this for complex tasks that require structured multi-phase reasoning."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "The reasoning task."},
            "max_cycles": {"type": "integer", "default": 8, "minimum": 1, "maximum": 20},
            "max_branches": {"type": "integer", "default": 4, "minimum": 0, "maximum": 10, "description": "Maximum cognitive forks allowed."},
            "max_depth": {"type": "integer", "default": 10, "minimum": 1},
            "max_tokens": {"type": "integer", "default": 50000, "minimum": 1000},
            "policy": {"type": "string", "enum": ["strict_diversity", "adversarial"]}
        },
        "required": ["task"]
    }
})

_DISPATCH = {
    "run_cognitive_loop": tool_run_cognitive_loop,
    "analyze_metrics": tool_analyze_metrics,
    "assess_hallucination": tool_assess_hallucination,
    "fingerprint_model": tool_fingerprint,
    "query_failures": tool_query_failures,
    "replay_diff": tool_replay_diff,
    "run_cognitive_ci": tool_run_ci,
    "run_runtime": tool_run_runtime,
}


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute a Claude tool call. Returns structured JSON response.

    Raises:
        KeyError: if tool name is unknown
        TypeError: if arguments are invalid
        ValueError: if argument values are out of range
    """
    if name not in _DISPATCH:
        return {"error": f"Unknown tool: {name}", "available": list(_DISPATCH.keys())}
    try:
        return _DISPATCH[name](**arguments)
    except Exception as e:  # noqa: BLE001 (any tool failure is reported back to the model)
        return {"error": str(e), "error_type": type(e).__name__, "tool": name}
