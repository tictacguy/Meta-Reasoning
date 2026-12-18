# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [semantic versioning](https://semver.org/).

## [Unreleased]

## [0.0.6] - 2026-12-18

### Changed
- `openai` is no longer installed with the package, because the library itself never imports it. The OpenAI example needs the new extra: `pip install "meta-reasoning[openai]"`.
- The license is declared as the SPDX expression `AGPL-3.0-or-later` (PEP 639), with `LICENSE` listed in `license-files`. The build needs setuptools 77 or later. (#8)
- Exceptions raised by a backend reach the caller as `BackendError`, with the original exception as `__cause__`. Code that caught the backend's own exception types around `engine.run()` should catch `BackendError` instead. (#19)
- The parser finds the protocol object when the model wraps it in a code fence or adds text before or after it. Before, such output was treated as unstructured and the controller received a default trace. Runs on the same model can therefore produce different traces than with 0.0.5. (#18)

### Added
- `py.typed` marker, so type checkers use the package annotations.
- `meta_reasoning.__version__`.
- Tests on Python 3.10 to 3.13 and a package build check in CI. (#14)
- A release workflow that publishes to PyPI with Trusted Publishing after an approval in the `pypi` environment, and `SECURITY.md` with private vulnerability reporting. (#28)
- Tests for the runtime, debugger, benchmark and hallucination modules. (#29)
- `MetaReasoningError` and `BackendError`, and a versioning and deprecation policy in `docs/versioning.md`. (#19)
- `OpenAICompatibleBackend`, a backend for any server that implements the OpenAI chat completions API, written with the standard library only. Plain `http://` is refused for hosts other than localhost unless `allow_insecure_http=True`, and the API key is kept out of `repr()`, errors and logs. (#20)
- `RetryingBackend`, which retries timeouts, connection errors and HTTP 408, 409, 429, 500, 502, 503 and 504 with exponential backoff. (#20)
- `TokenUsage` on each `CycleResult` and on `EngineResult`, and `CognitiveEngine(max_tokens=...)`, a token budget that ends the run with `final_outcome == "budget_exhausted"`. (#20)
- `ruff` and `mypy --strict` run in CI and must pass. (#16)
- `StructuredOutput.parse_status`: `parsed`, `repaired` or `unstructured`, to see how each model output was read. (#18)
- `protocol_json_schema()` and `ProtocolOutput`: the output protocol as a JSON Schema, for servers that accept a response schema. (#18)
- `meta_reasoning.agent`: a supervisor for agent loops. After each step it decides whether to continue, retry, finish, stop or escalate, from observable signals only: tool calls and their arguments, tool errors, proposed answers, tokens and time. Limits on steps, tokens and time always end the run. (#38)
- `AgentLoop`, a tool-calling agent loop run by that supervisor, with `before_step`, `after_step` and `on_escalate` hooks. `Tool` declares a function the model may call; only declared tools run, each with a timeout and a cap on output length. `OpenAICompatibleBackend.chat()` and `RetryingBackend.chat()` send tool definitions and return tool calls. (#40)
- Agent runs can be exported as JSON with `AgentResult.to_dict()` and `save()`: outcome, totals, policy, and each step with its tool calls, timing and decision. Content (task, answer, tool arguments and outputs) is left out unless `include_content=True`. Each decision is also logged on the `meta_reasoning.agent` logger with structured fields and no content. (#21)
- `meta_reasoning.agent.mcp.mcp_tools()` exposes tools from an MCP server over stdio as `Tool` objects, with the optional extra `pip install "meta-reasoning[mcp]"`. Only the tools named in `allow` are exposed. The server starts without a shell and, by default, with a minimal environment. Calls have a timeout, arguments are checked against the tool's input schema, outputs and descriptions are cut, and server errors raise `MCPToolError`. (#44)
- `Tool(dangerous=True)` and `AgentLoop(approve=...)`. A dangerous tool runs only when `approve` returns `True`; without an approver it is refused, and the refusal counts as a failed tool call. MCP tools are dangerous unless listed in `trusted`. (#44)
- CI measures test coverage of the package and fails below 84%, and runs the mock example on every Python version. (#22)

### Fixed
- `Mutation.to_prompt_constraint()` raises a clear `ValueError` for a BAN or REQUIRE mutation without a target, instead of an `AttributeError`. (#16)
- The runtime snapshot no longer fails when the last trace has no moves. (#16)
- `Substrate` no longer crashes when the model returns JSON that is not an object, a trace given as a list, unknown move labels, or invalid numbers. Unknown moves are logged as warnings and the output falls back to a default trace. (#12)
- `Substrate` no longer raises `TypeError` when a backend returns non-string content. (#18)

[Unreleased]: https://github.com/tictacguy/MetaReasoning/compare/v0.0.6...HEAD
[0.0.6]: https://github.com/tictacguy/MetaReasoning/compare/v0.0.5...v0.0.6
