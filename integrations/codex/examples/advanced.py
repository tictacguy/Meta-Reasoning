"""Advanced example: full cognitive evaluation pipeline."""
from integrations.codex.api import (
    AssessHallucinationInput,
    FingerprintInput,
    MetaReasoningAPI,
    RunCIInput,
    RunCognitiveLoopInput,
)

api = MetaReasoningAPI()
task = "Is free will compatible with a deterministic universe?"

# Step 1: Run governed loop
loop = api.run_cognitive_loop(RunCognitiveLoopInput(task=task, max_cycles=5, policy="strict_diversity"))
print(f"Loop: {loop.final_outcome}, {loop.total_cycles} cycles")

# Step 2: Assess hallucination risk per cycle
for cycle in loop.cycles:
    risk = api.assess_hallucination(AssessHallucinationInput(
        moves=cycle.moves,
        depth=cycle.depth,
        confidence_markers=1,
    ))
    print(f"  Cycle {cycle.cycle}: risk={risk.score:.2f}, triggers={risk.triggers}")

# Step 3: Fingerprint
fp = api.fingerprint_model(FingerprintInput(task=task, model_name="my_model"))
print(f"\nFingerprint: entropy={fp.avg_entropy:.2f}, stall={fp.stall_rate:.1%}")
print(f"  Preferred: {fp.dominant_moves}")
print(f"  Distribution: {fp.move_distribution}")

# Step 4: CI assertions
ci = api.run_cognitive_ci(RunCIInput(task=task, min_entropy=0.5, min_move_diversity=2))
print(f"\nCI: {'PASSED' if ci.passed else 'FAILED'}")
for a in ci.assertions:
    print(f"  {'✓' if a.passed else '✗'} {a.name}: {a.message}")
