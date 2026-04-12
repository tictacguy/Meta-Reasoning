# Codex Integration

Meta-Reasoning exposed as a typed, explicit Python API optimized for code-generation workflows. Every input and output is a Pydantic model. No runtime magic. No reflection. Codex can generate correct calls by reading the type definitions.

## Install

```bash
pip install meta-reasoning
```

## Files

```
integrations/codex/
├── api.py              # Typed API class + all Pydantic models
├── examples/
│   ├── simple.py       # One-call example
│   ├── advanced.py     # Full pipeline: loop → hallucination → fingerprint → CI
│   └── failure_handling.py  # Error recovery patterns
└── README.md
```

## Quick Start

```python
from integrations.codex.api import MetaReasoningAPI, AnalyzeMetricsInput

api = MetaReasoningAPI()
result = api.analyze_metrics(AnalyzeMetricsInput(
    moves=["deduction", "deduction", "analogy"],
    depth=3,
))
print(result.entropy)          # 0.9183
print(result.dominant_move)    # "deduction"
print(result.premature_closure)  # 0.6267
```

## Available Methods

| Method | Input Type | Output Type | Cost |
|--------|-----------|-------------|------|
| `run_cognitive_loop` | `RunCognitiveLoopInput` | `CognitiveLoopResult` | High (LLM calls) |
| `analyze_metrics` | `AnalyzeMetricsInput` | `MetricsResult` | Negligible |
| `assess_hallucination` | `AssessHallucinationInput` | `HallucinationResult` | Negligible |
| `fingerprint_model` | `FingerprintInput` | `FingerprintResult` | High (LLM calls) |
| `query_failures` | `QueryFailuresInput` | `FailureQueryResult` | High (LLM calls) |
| `replay_diff` | `ReplayDiffInput` | `ReplayDiffResult` | Negligible |
| `run_cognitive_ci` | `RunCIInput` | `CIResult` | High (LLM calls) |

## Type Contracts

All inputs are validated at construction time via Pydantic:

```python
from integrations.codex.api import RunCognitiveLoopInput

# This raises ValidationError immediately — never reaches the API
RunCognitiveLoopInput(task="", max_cycles=100)  # max_cycles must be <= 20
```

All outputs are typed Pydantic models with autocomplete support:

```python
result = api.run_cognitive_loop(RunCognitiveLoopInput(task="..."))
result.final_outcome    # str
result.total_cycles     # int
result.cycles[0].metrics.entropy  # float
result.cycles[0].moves  # list[str]
```

## Error Handling

Three layers of error handling:

1. **Pydantic validation** — catches bad inputs before execution
2. **ValueError** — catches invalid enum values (e.g., unknown move names)
3. **Structured error responses** — all errors are machine-readable

```python
try:
    api.analyze_metrics(AnalyzeMetricsInput(moves=["invalid_move"]))
except ValueError as e:
    print(e)  # "'invalid_move' is not a valid CognitiveMove"
```
