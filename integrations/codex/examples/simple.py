"""Simple example: analyze a reasoning trace."""
from integrations.codex.api import AnalyzeMetricsInput, MetaReasoningAPI

api = MetaReasoningAPI()
result = api.analyze_metrics(AnalyzeMetricsInput(
    moves=["deduction", "deduction", "analogy"],
    depth=3,
))
print(f"Entropy: {result.entropy}")
print(f"Dominant: {result.dominant_move}")
print(f"Closure: {result.premature_closure}")
