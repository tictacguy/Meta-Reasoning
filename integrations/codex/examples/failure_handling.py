"""Failure handling example: invalid inputs, error recovery."""
from pydantic import ValidationError
from integrations.codex.api import MetaReasoningAPI, AnalyzeMetricsInput, QueryFailuresInput

api = MetaReasoningAPI()

# 1. Pydantic catches invalid input at construction time
try:
    bad_input = AnalyzeMetricsInput(moves=["deduction"], depth=-1)  # depth must be >= 0
except ValidationError as e:
    print(f"Validation error (caught before execution):\n{e}")

# 2. Runtime error: invalid move name
try:
    result = api.analyze_metrics(AnalyzeMetricsInput(moves=["not_a_real_move"]))
except ValueError as e:
    print(f"\nRuntime ValueError: {e}")

# 3. Querying failures — the system handles empty results gracefully
result = api.query_failures(QueryFailuresInput(
    task="trivial task",
    max_cycles=2,
    policy="adversarial",
    max_entropy=0.1,  # very strict filter
))
print(f"\nFailure query: {result.total_failures} total, {result.filtered_count} matched filter")
print(f"By reason: {result.by_reason}")
