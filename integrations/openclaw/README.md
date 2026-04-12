# OpenClaw Integration

Meta-Reasoning as a declarative, introspectable plugin for OpenClaw agents.

## Install

```bash
pip install meta-reasoning
```

## Files

```
integrations/openclaw/
├── plugin.py           # Plugin class with discover/inspect/execute
├── capabilities.json   # Declarative capability manifest
└── README.md
```

## Discovery

```python
from integrations.openclaw.plugin import MetaReasoningPlugin

plugin = MetaReasoningPlugin()

# What can I do?
for cap in plugin.discover():
    print(f"{cap['id']:25s} cost={cap['cost']:10s} risk={cap['risk']}")

# run_cognitive_loop        cost=high       risk=low
# analyze_metrics           cost=negligible risk=none
# assess_hallucination      cost=negligible risk=none
# fingerprint_model         cost=high       risk=low
# query_failures            cost=high       risk=low
# replay_diff               cost=negligible risk=none
# run_cognitive_ci          cost=high       risk=none
```

## Introspection

```python
# What happens if analyze_metrics fails?
info = plugin.inspect("analyze_metrics")
print(info["failure_modes"])
# [{"condition": "invalid move name", "outcome": "ValueError", "severity": "error"}]

print(info["side_effects"])  # []
print(info["idempotent"])    # True
print(info["cost"])          # "negligible"
```

## Execution

```python
result = plugin.execute("analyze_metrics", {
    "moves": ["deduction", "deduction", "analogy"],
    "depth": 3,
})
# {
#   "status": "success",
#   "capability": "analyze_metrics",
#   "result": {
#     "entropy": 0.9183,
#     "dominant_move": "deduction",
#     "premature_closure": 0.6267,
#     ...
#   }
# }
```

## Autonomous Chaining

```python
# OpenClaw asks: "How do I evaluate a model?"
chain = plugin.plan_chain("evaluate_model")
for step in chain:
    print(f"  Step {step['step']}: {step['capability']} — {step['reason']}")

# Step 1: run_cognitive_loop — Generate cognitive trajectory
# Step 2: fingerprint_model — Build behavioral profile
# Step 3: query_failures — Map failure patterns

# Execute the chain
for step in chain:
    result = plugin.execute(step["capability"], {"task": "Is free will real?"})
    print(f"  {step['capability']}: {result['status']}")
```

## Real Execution Trace

```
>>> plugin.execute("run_cognitive_loop", {"task": "Is consciousness computable?", "max_cycles": 3})
{
  "status": "success",
  "capability": "run_cognitive_loop",
  "result": {
    "task": "Is consciousness computable?",
    "final_outcome": "max_cycles_reached",
    "total_cycles": 3,
    "cycles": [
      {"cycle": 1, "outcome": "continued", "moves": ["deduction","deduction","deduction"], "metrics": {"entropy": 0.0, "dominant_move": "deduction"}},
      {"cycle": 2, "outcome": "continued", "moves": ["analogy","contradiction","compression"], "metrics": {"entropy": 1.585, "dominant_move": null}},
      {"cycle": 3, "outcome": "continued", "moves": ["narrative_simulation","abduction"], "metrics": {"entropy": 1.0, "dominant_move": null}}
    ],
    "failure_count": 0
  }
}
```

## Error Handling

```python
result = plugin.execute("analyze_metrics", {"moves": ["invalid"]})
# {
#   "status": "error",
#   "capability": "analyze_metrics",
#   "error": "'invalid' is not a valid CognitiveMove",
#   "error_type": "ValueError",
#   "recovery": "Check input validity. Expected failure: invalid move name"
# }
```
