"""Supervision of agent loops.

The controller watches what an agent does at each step (the tools it calls, whether they work,
what it proposes as an answer, what it spends) and decides whether to continue, retry, finish,
stop or ask for help.
"""

from .loop import AgentLoop, AgentResult, EscalationRequest, ToolCallingBackend
from .supervision import (
    Action,
    Decision,
    Step,
    SupervisionPolicy,
    Supervisor,
    ToolCall,
    ToolResult,
)
from .tools import Tool, run_tool

__all__ = [
    "Action",
    "AgentLoop",
    "AgentResult",
    "Decision",
    "EscalationRequest",
    "Step",
    "SupervisionPolicy",
    "Supervisor",
    "Tool",
    "ToolCall",
    "ToolCallingBackend",
    "ToolResult",
    "run_tool",
]
