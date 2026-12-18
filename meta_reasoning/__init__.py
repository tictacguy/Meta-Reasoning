"""
Meta-Reasoning SDK

Reasoning is not a property of the model:
it is an emergent dynamic of external control.
"""

from importlib.metadata import PackageNotFoundError, version

from .controller import CognitiveController
from .errors import BackendError, MetaReasoningError
from .providers import OpenAICompatibleBackend, RetryingBackend
from .usage import TokenUsage
from .engine import CognitiveEngine, CycleResult, EngineResult
from .ledger import EpistemicLedger, FailureAtlas
from .metrics import compute_metrics
from .mutations import generate_mutations
from .substrate import LLMBackend, Substrate
from .types import (
    CognitiveMetrics,
    CognitiveMove,
    LedgerEntry,
    Mutation,
    MutationType,
    ParseStatus,
    ProtocolOutput,
    ReasoningTrace,
    StructuredOutput,
    protocol_json_schema,
)

# Feature 1: Reasoning Debugger
from .debugger import ReasoningDebugger, DebugSnapshot, BreakpointFn

# Feature 2: Reasoning Policies
from .policies import ReasoningPolicy, PolicyRule, strict_diversity_policy, adversarial_policy

# Feature 3 & 4: Benchmarking & Fingerprinting
from .benchmark import (
    CognitiveFingerprint,
    BenchmarkResult,
    benchmark_models,
    fingerprint_from_result,
)

# Feature 6: Deterministic Replay
from .replay import ReplaySession, record_session

# Feature 7: Anti-Hallucination
from .hallucination import HallucinationRisk, assess_hallucination_risk

# Feature 8: Mutation Plugins
from .plugins import PluginRegistry, MutationPlugin, MetricPlugin, get_default_registry

# Feature 9: CI/CD for Reasoning
from .ci import (
    CognitiveCI,
    CIReport,
    CognitiveAssertionSpec,
    assert_min_entropy,
    assert_max_stall_rate,
    assert_max_closure,
    assert_no_total_stall,
    assert_min_move_diversity,
)

# Feature 10: Reasoning Runtime
from .runtime import (
    ReasoningRuntime,
    RuntimeResult,
    RuntimeFailure,
    CognitiveState,
    FailureType,
    ReasoningBudget,
    StateSnapshot,
    ForkResult,
    DEFAULT_TRANSITIONS,
    default_transition_policy,
)

try:
    __version__ = version("meta-reasoning")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    # Errors
    "MetaReasoningError",
    "BackendError",
    # Backends and usage
    "OpenAICompatibleBackend",
    "RetryingBackend",
    "TokenUsage",
    # Core
    "CognitiveController",
    "CognitiveEngine",
    "CognitiveMetrics",
    "CognitiveMove",
    "CycleResult",
    "EngineResult",
    "EpistemicLedger",
    "LedgerEntry",
    "LLMBackend",
    "Mutation",
    "MutationType",
    "ReasoningTrace",
    "StructuredOutput",
    "ParseStatus",
    "ProtocolOutput",
    "protocol_json_schema",
    "Substrate",
    "compute_metrics",
    "generate_mutations",
    # Feature 1: Debugger
    "ReasoningDebugger",
    "DebugSnapshot",
    "BreakpointFn",
    # Feature 2: Policies
    "ReasoningPolicy",
    "PolicyRule",
    "strict_diversity_policy",
    "adversarial_policy",
    # Feature 3 & 4: Benchmark & Fingerprint
    "CognitiveFingerprint",
    "BenchmarkResult",
    "benchmark_models",
    "fingerprint_from_result",
    # Feature 5: Failure Atlas
    "FailureAtlas",
    # Feature 6: Replay
    "ReplaySession",
    "record_session",
    # Feature 7: Anti-Hallucination
    "HallucinationRisk",
    "assess_hallucination_risk",
    # Feature 8: Plugins
    "PluginRegistry",
    "MutationPlugin",
    "MetricPlugin",
    "get_default_registry",
    # Feature 9: CI/CD
    "CognitiveCI",
    "CIReport",
    "CognitiveAssertionSpec",
    "assert_min_entropy",
    "assert_max_stall_rate",
    "assert_max_closure",
    "assert_no_total_stall",
    "assert_min_move_diversity",
    # Feature 10: Runtime
    "ReasoningRuntime",
    "RuntimeResult",
    "RuntimeFailure",
    "CognitiveState",
    "FailureType",
    "ReasoningBudget",
    "StateSnapshot",
    "ForkResult",
    "DEFAULT_TRANSITIONS",
    "default_transition_policy",
]
