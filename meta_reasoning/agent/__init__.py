"""Supervision of agent loops.

The controller watches what an agent does at each step (the tools it calls, whether they work,
what it proposes as an answer, what it spends) and decides whether to continue, retry, finish,
stop or ask for help.
"""

from .supervision import (
    Action,
    Decision,
    Step,
    SupervisionPolicy,
    Supervisor,
    ToolCall,
    ToolResult,
)

__all__ = [
    "Action",
    "Decision",
    "Step",
    "SupervisionPolicy",
    "Supervisor",
    "ToolCall",
    "ToolResult",
]
