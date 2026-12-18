"""Tools from local MCP servers, as agent tools.

Install the extra: ``pip install "meta-reasoning[mcp]"``.

Only local servers are supported. The server is started as a child process from a command you
give, without a shell, and the client talks to it over stdin and stdout. Nothing is exposed
until you allow it by name. Every allowed tool is ``dangerous``, so each call needs the agent
loop's ``approve`` callback, unless you list the tool in ``trusted``.

```python
from meta_reasoning.agent import AgentLoop
from meta_reasoning.agent.mcp import mcp_tools

with mcp_tools("python", ["notes_server.py"], allow=["search_notes", "delete_note"],
               trusted=["search_notes"]) as tools:
    result = AgentLoop(backend, tools, approve=ask_the_user).run("...")
```

The MCP SDK is asynchronous and the agent loop is not, so the client runs on an event loop in
a background thread while the ``with`` block is open. The server is stopped when the block
closes, and its tools cannot be called after that.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sys
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO

from ..errors import MCPToolError
from .tools import _NAME, Tool

_MAX_DESCRIPTION = 300

# JSON Schema types checked before a call. Other types, unions and missing types pass unchecked.
_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,),
    "array": (list,), "object": (dict,), "null": (type(None),),
}


@contextmanager
def mcp_tools(
    command: str,
    args: Sequence[str] = (),
    *,
    allow: Iterable[str],
    trusted: Iterable[str] = (),
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    prefix: str = "",
    startup_timeout: float = 30.0,
    call_timeout: float = 60.0,
    max_output_chars: int = 4000,
    errlog: TextIO | None = None,
) -> Iterator[list[Tool]]:
    """Start a local MCP server and yield its allowed tools as agent tools.

    Args:
        command: executable that starts the server. It is run directly, without a shell.
        args: its arguments.
        allow: names of the server's tools to expose. Required: no tool is exposed by default.
            A name the server does not offer raises ``ValueError``.
        trusted: allowed tools that run without approval. Every other allowed tool is
            ``dangerous``. Hints a server sends about its own tools (such as read-only) are not
            used, because the server is the one making the claim.
        env: environment of the server process. By default it gets only a few basic variables
            (``HOME``, ``PATH``, ``USER`` and similar), not the environment of your program, so
            secrets are not passed on unless you pass them here.
        cwd: working directory of the server process.
        prefix: added to every tool name, to avoid clashes with other tools.
        startup_timeout: seconds allowed to start the server and list its tools, after which
            ``TimeoutError`` is raised. A server that fails to start raises ``MCPToolError``.
        call_timeout: seconds allowed for each tool call.
        max_output_chars: longer tool results are cut to this length.
        errlog: where the server's stderr goes; the default is ``sys.stderr``.
    """
    try:
        from mcp import StdioServerParameters
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            'MCP support needs the mcp package: pip install "meta-reasoning[mcp]"') from exc

    allowed = list(dict.fromkeys(allow))
    if not allowed:
        raise ValueError("allow must name at least one tool")
    trusted_set = set(trusted)
    if not trusted_set <= set(allowed):
        extra = ", ".join(sorted(trusted_set - set(allowed)))
        raise ValueError(f"trusted tools must also be allowed: {extra}")
    for name in allowed:
        if not _NAME.match(prefix + name):
            raise ValueError(f"tool name {prefix + name!r} must be 1-64 letters, digits, _ or -")

    params = StdioServerParameters(command=command, args=list(args),
                                   env=dict(env) if env is not None else None,
                                   cwd=str(cwd) if cwd is not None else None)
    client = _Client(params, errlog or sys.stderr)
    try:
        listed = client.start(startup_timeout)
        missing = [name for name in allowed if name not in listed]
        if missing:
            raise ValueError(f"the MCP server does not offer: {', '.join(missing)}")
        yield [_wrap(client, listed[name], prefix + name, name in trusted_set, call_timeout,
                     max_output_chars) for name in allowed]
    finally:
        client.close()


class _Client:
    """An MCP client session kept open on an event loop in a background thread."""

    def __init__(self, params: Any, errlog: TextIO) -> None:
        self._params = params
        self._errlog = errlog
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-client",
                                        daemon=True)
        self._thread.start()
        self._session: Any = None
        self._stop: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None
        self._done = threading.Event()
        self.closed = False

    def start(self, timeout: float) -> dict[str, Any]:
        ready: concurrent.futures.Future[dict[str, Any]] = concurrent.futures.Future()
        asyncio.run_coroutine_threadsafe(self._serve(ready), self._loop)
        try:
            return ready.result(timeout)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"the MCP server did not start within {timeout:g} s") from None
        except Exception as exc:  # the server exited, could not be found, or broke the protocol
            raise MCPToolError(f"the MCP server did not start: {exc}") from exc

    async def _serve(self, ready: concurrent.futures.Future[dict[str, Any]]) -> None:
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client

        self._stop = asyncio.Event()
        self._task = asyncio.current_task()
        try:
            async with stdio_client(self._params, errlog=self._errlog) as (read, write), \
                    ClientSession(read, write) as session:
                await session.initialize()
                listed = await _list_tools(session)
                self._session = session
                ready.set_result(listed)
                await self._stop.wait()
        except BaseException as exc:
            # The SDK runs in an anyio task group, which wraps errors in exception groups.
            if not ready.done():
                ready.set_exception(_unwrap(exc))
            if not isinstance(exc, Exception):
                raise
        finally:
            self._done.set()

    def call(self, name: str, arguments: dict[str, Any], timeout: float) -> Any:
        if self.closed or self._session is None:
            raise MCPToolError(f"the MCP session for {name!r} is closed")
        future = asyncio.run_coroutine_threadsafe(self._session.call_tool(name, arguments),
                                                  self._loop)
        try:
            return future.result(timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError(f"MCP tool {name!r} did not answer within {timeout:g} s") from None

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True

        def stop() -> None:
            # A running session ends cleanly; one still starting is cancelled. Either way the
            # SDK's own cleanup terminates the server process before ``_serve`` returns.
            if self._session is not None and self._stop is not None:
                self._stop.set()
            elif self._task is not None:
                self._task.cancel()

        self._loop.call_soon_threadsafe(stop)
        if self._task is not None or self._stop is not None:
            self._done.wait(timeout=10)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=10)
        if not self._thread.is_alive():
            self._loop.close()


async def _list_tools(session: Any) -> dict[str, Any]:
    from mcp.types import PaginatedRequestParams

    listed: dict[str, Any] = {}
    cursor = None
    while True:
        page = await (session.list_tools() if cursor is None
                      else session.list_tools(params=PaginatedRequestParams(cursor=cursor)))
        for t in page.tools:
            listed[t.name] = t
        cursor = getattr(page, "next_cursor", None)
        if not cursor:
            return listed


def _unwrap(exc: BaseException) -> BaseException:
    while len(getattr(exc, "exceptions", ())) == 1:
        exc = exc.exceptions[0]  # type: ignore[attr-defined]
    return exc


def _wrap(client: _Client, spec: Any, local_name: str, trusted: bool, call_timeout: float,
          max_output_chars: int) -> Tool:
    schema: dict[str, Any] = dict(spec.input_schema or {"type": "object", "properties": {}})
    remote_name = spec.name

    def call(**kwargs: Any) -> Any:
        problem = check_arguments(schema, kwargs)
        if problem:
            raise ValueError(problem)
        result = client.call(remote_name, kwargs, call_timeout)
        return _result_value(local_name, result, max_output_chars)

    description = " ".join((spec.description or f"MCP tool {remote_name}").split())
    return Tool(local_name, description[:_MAX_DESCRIPTION], call, schema,
                timeout=call_timeout + 5, dangerous=not trusted)


def check_arguments(schema: Mapping[str, Any], arguments: Mapping[str, Any]) -> str | None:
    """Check arguments against the top level of a JSON Schema object.

    Checks required properties, unknown properties (unless ``additionalProperties`` allows
    them) and simple types. Returns a description of the first problem, or None.
    """
    properties = schema.get("properties") or {}
    for name in schema.get("required") or []:
        if name not in arguments:
            return f"missing required argument {name!r}"
    if schema.get("additionalProperties") is not True:
        unknown = sorted(set(arguments) - set(properties))
        if unknown:
            return f"unknown arguments: {', '.join(unknown)}"
    for name, value in arguments.items():
        prop = properties.get(name)
        kind = prop.get("type") if isinstance(prop, dict) else None
        types = _JSON_TYPES.get(kind) if isinstance(kind, str) else None
        if types is None:
            continue
        is_bool = isinstance(value, bool)
        if not isinstance(value, types) or (is_bool and kind in ("integer", "number")):
            return f"argument {name!r} must be of type {kind}"
    return None


def _result_value(name: str, result: Any, max_output_chars: int) -> Any:
    if not hasattr(result, "is_error"):
        raise MCPToolError(f"MCP tool {name!r} asked for input, which is not supported")
    texts = [getattr(c, "text", None) or f"[{getattr(c, 'type', 'unknown')} content omitted]"
             for c in result.content or []]
    if result.is_error:
        raise MCPToolError(f"MCP tool {name!r} failed: {' '.join(texts)[:500]}")
    structured = result.structured_content
    value: Any
    if isinstance(structured, dict) and set(structured) == {"result"}:
        value = structured["result"]  # how the SDK wraps a plain return value
    elif structured is not None:
        value = structured
    else:
        value = "\n".join(texts)
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) > max_output_chars:
        return text[:max_output_chars] + f"\n[cut at {max_output_chars} characters]"
    return value
