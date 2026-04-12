# Claude Code Integration

Meta-Reasoning exposed as native Claude tools. Claude can plan multi-step cognitive governance executions, call tools sequentially, and reason over structured outputs.

## Install

```bash
pip install meta-reasoning
```

No additional dependencies. The integration is pure Python.

## Files

```
integrations/claude/
├── tools.py          # Tool definitions + execution dispatcher
├── schemas/
│   └── tools.json    # Standalone JSON schemas (portable)
└── README.md
```

## Minimal Example

```python
from integrations.claude.tools import CLAUDE_TOOLS, execute_tool

# 1. Pass CLAUDE_TOOLS to Claude as tool definitions
#    (each entry has name, description, input_schema)

# 2. When Claude returns a tool_use block, dispatch it:
result = execute_tool("analyze_metrics", {
    "moves": ["deduction", "deduction", "deduction"],
    "depth": 2,
    "confidence_markers": 4,
})
# → {"entropy": 0.0, "dominant_move": "deduction", "premature_closure": 0.7333, ...}
```

## Multi-Step Reasoning Example

Claude can chain tools to perform cognitive analysis:

```
User: "Analyze whether GPT-4o is prone to hallucination on philosophical questions."

Claude's plan:
  1. run_cognitive_loop(task="Is consciousness reducible?", max_cycles=5)
  2. For each cycle, assess_hallucination(moves=..., depth=..., confidence_markers=...)
  3. fingerprint_model(task="Is consciousness reducible?", model_name="gpt-4o")
  4. Synthesize findings
```

```python
# Step 1: Run the loop
loop = execute_tool("run_cognitive_loop", {
    "task": "Is consciousness reducible to computation?",
    "max_cycles": 5,
})

# Step 2: Assess hallucination risk per cycle
for cycle in loop["cycles"]:
    risk = execute_tool("assess_hallucination", {
        "moves": cycle["moves"],
        "depth": cycle["depth"],
        "confidence_markers": 1,  # from trace
    })
    print(f"Cycle {cycle['cycle']}: risk={risk['score']}, triggers={risk['triggers']}")

# Step 3: Fingerprint
fp = execute_tool("fingerprint_model", {
    "task": "Is consciousness reducible to computation?",
    "model_name": "gpt-4o",
})
print(f"Stall rate: {fp['stall_rate']}, Preferred: {fp['dominant_moves']}")
```

## Tool Responses

All responses are:
- **Deterministic** — same inputs produce same outputs (with mock backend)
- **Structured** — pure JSON, no natural language unless in `content` fields
- **Machine-readable** — errors return `{"error": "...", "error_type": "...", "tool": "..."}`

## Error Handling

```python
result = execute_tool("unknown_tool", {})
# → {"error": "Unknown tool: unknown_tool", "available": ["run_cognitive_loop", ...]}

result = execute_tool("analyze_metrics", {"moves": ["invalid_move"]})
# → {"error": "'invalid_move' is not a valid CognitiveMove", "error_type": "ValueError", "tool": "analyze_metrics"}
```
