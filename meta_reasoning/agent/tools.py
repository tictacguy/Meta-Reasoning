"""Tools an agent may call, and how they are run.

Only tools passed to the loop can run: a call to any other name is refused and reported back to
the model. Each call runs in its own thread with a timeout, and its output is cut to a maximum
length before it goes back into the conversation. Nothing here evaluates code.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .supervision import ToolCall, ToolResult

_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class Tool:
    """A function the model may call.

    ``parameters`` is the JSON Schema of the arguments, sent to the model as is. The function
    receives the arguments as keyword arguments. Its return value is sent back to the model as
    text: strings as they are, anything else as JSON.

    ``timeout`` bounds how long the loop waits for the function. A function that runs past it
    keeps running in its background thread until it returns, so tools should also bound their
    own work (for example with timeouts on network calls).

    ``dangerous`` tools run only when the loop's ``approve`` callback accepts the call; without
    a callback they are refused. It is False by default for tools defined this way, because the
    caller wrote the function and chose to hand it to the agent. Tools that come from outside
    the program, such as MCP servers (see ``meta_reasoning.agent.mcp``), are dangerous by
    default.
    """

    name: str
    description: str
    function: Callable[..., Any]
    parameters: Mapping[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}})
    timeout: float = 30.0
    dangerous: bool = False

    def __post_init__(self) -> None:
        if not _NAME.match(self.name):
            raise ValueError(f"tool name {self.name!r} must be 1-64 letters, digits, _ or -")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")

    def spec(self) -> dict[str, Any]:
        """The tool definition in the OpenAI chat completions format."""
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": dict(self.parameters)}}


def run_tool(tool: Tool, arguments: Mapping[str, Any], max_output_chars: int = 4000) -> ToolResult:
    """Run one tool call with its timeout. Never raises: failures become a failed result."""
    call = ToolCall(tool.name, dict(arguments))
    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = tool.function(**arguments)
        except Exception as e:  # noqa: BLE001 (any tool failure is reported back to the model)
            outcome["error"] = f"{type(e).__name__}: {e}"

    worker = threading.Thread(target=target, name=f"tool-{tool.name}", daemon=True)
    worker.start()
    worker.join(tool.timeout)
    if worker.is_alive():
        return ToolResult(call, ok=False, output=f"timed out after {tool.timeout:g} s")
    if "error" in outcome:
        return ToolResult(call, ok=False, output=_cut(outcome["error"], max_output_chars))
    value = outcome.get("value")
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return ToolResult(call, ok=True, output=_cut(text, max_output_chars))


def _cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[output cut: {len(text) - limit} more characters]"
