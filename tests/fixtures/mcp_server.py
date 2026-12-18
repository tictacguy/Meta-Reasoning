"""A small MCP server used by the tests. It runs over stdio and never touches the network."""

from __future__ import annotations

import os
import time

from mcp.server.mcpserver import MCPServer

server = MCPServer("meta-reasoning-test")


@server.tool(description="Add two integers.")
def add(a: int, b: int) -> int:
    return a + b


@server.tool(description="Return the text unchanged.")
def echo(text: str) -> str:
    return text


@server.tool(description="Delete a note. Used to test approval.")
def delete_note(note_id: str) -> str:
    return f"deleted {note_id}"


@server.tool(description="Always fails.")
def fail() -> str:
    raise RuntimeError("this tool always fails")


@server.tool(description="Sleep for a while.")
def slow(seconds: float) -> str:
    time.sleep(seconds)
    return "done"


@server.tool(description="Return a long text.")
def big(size: int) -> str:
    return "x" * size


@server.tool(description="Report whether an environment variable is set in the server.")
def has_env(name: str) -> bool:
    return name in os.environ


@server.tool(name="dotted.name", description="A tool whose name is not a valid agent tool name.")
def dotted() -> str:
    return "dotted"


if __name__ == "__main__":
    server.run("stdio")
