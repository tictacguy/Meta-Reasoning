"""Tests for token usage, the OpenAI-compatible backend, retries and token budgets."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from meta_reasoning import (
    BackendError,
    CognitiveEngine,
    OpenAICompatibleBackend,
    ReasoningBudget,
    ReasoningRuntime,
    RetryingBackend,
    Substrate,
    TokenUsage,
)

TRACE = {"moves": ["deduction", "analogy", "abduction"], "depth": 3, "confidence_markers": 1,
         "abstraction_level": "medium"}


# ---------------------------------------------------------------------------
# TokenUsage
# ---------------------------------------------------------------------------

def test_usage_reads_both_formats_and_ignores_garbage():
    assert TokenUsage.from_response({"usage": {"input_tokens": 3, "output_tokens": 4}}) == TokenUsage(3, 4)
    assert TokenUsage.from_response({"usage": {"prompt_tokens": 5, "completion_tokens": 6}}) == TokenUsage(5, 6)
    assert TokenUsage.from_response({"usage": {"input_tokens": -1, "output_tokens": "x"}}) == TokenUsage()
    assert TokenUsage.from_response({"content": "no usage"}) == TokenUsage()
    assert TokenUsage.from_response(None) == TokenUsage()
    assert (TokenUsage(1, 2) + TokenUsage(3, 4)).total_tokens == 10


# ---------------------------------------------------------------------------
# OpenAI-compatible backend against a local HTTP server
# ---------------------------------------------------------------------------

class _Server:
    def __init__(self, status: int = 200, body: Any = None) -> None:
        self.status, self.body, self.requests = status, body, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers["Content-Length"])
                outer.requests.append({"path": self.path, "headers": dict(self.headers),
                                       "body": json.loads(self.rfile.read(length))})
                payload = json.dumps(outer.body).encode()
                self.send_response(outer.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: Any) -> None:
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    servers = []

    def make(status: int = 200, body: Any = None) -> _Server:
        s = _Server(status, body)
        servers.append(s)
        return s
    yield make
    for s in servers:
        s.close()


def _completion(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7}}


def test_openai_backend_sends_the_request_and_returns_content_and_usage(server):
    s = server(body=_completion("hello"))
    b = OpenAICompatibleBackend("m", base_url=s.url, api_key="k", json_mode=True, max_tokens=50,
                                extra_body={"seed": 1})
    out = b.generate([{"role": "user", "content": "hi"}])
    assert out["content"] == "hello"
    assert TokenUsage.from_response(out) == TokenUsage(11, 7)
    req = s.requests[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer k"
    assert req["body"]["response_format"] == {"type": "json_object"}
    assert req["body"]["max_tokens"] == 50 and req["body"]["seed"] == 1


def test_openai_backend_without_key_sends_no_auth_header(server, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = server(body=_completion("x"))
    OpenAICompatibleBackend("m", base_url=s.url).generate([{"role": "user", "content": "hi"}])
    assert "Authorization" not in s.requests[0]["headers"]


@pytest.mark.parametrize("status, retryable", [(429, True), (503, True), (400, False), (401, False)])
def test_openai_backend_http_errors(server, status, retryable):
    s = server(status=status, body={"error": "nope"})
    with pytest.raises(BackendError) as info:
        OpenAICompatibleBackend("m", base_url=s.url).generate([{"role": "user", "content": "hi"}])
    assert info.value.retryable is retryable
    assert str(status) in str(info.value)


def test_openai_backend_unreachable_server_is_retryable():
    b = OpenAICompatibleBackend("m", base_url="http://127.0.0.1:9/v1", timeout=2)
    with pytest.raises(BackendError) as info:
        b.generate([{"role": "user", "content": "hi"}])
    assert info.value.retryable


def test_openai_backend_rejects_unexpected_shape(server):
    s = server(body={"unexpected": True})
    with pytest.raises(BackendError, match="unexpected response shape"):
        OpenAICompatibleBackend("m", base_url=s.url).generate([{"role": "user", "content": "hi"}])


# ---------------------------------------------------------------------------
# Retries
# ---------------------------------------------------------------------------

class _Flaky:
    def __init__(self, failures: list[Exception]) -> None:
        self.failures, self.calls = list(failures), 0

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return {"content": "ok"}


def test_retry_recovers_from_transient_errors_with_growing_delays():
    delays: list[float] = []
    flaky = _Flaky([BackendError("rate limited", retryable=True), TimeoutError()])
    out = RetryingBackend(flaky, attempts=3, initial_delay=1.0, sleep=delays.append).generate([])
    assert out == {"content": "ok"} and flaky.calls == 3
    assert len(delays) == 2 and 0.5 <= delays[0] <= 1.0 and 1.0 <= delays[1] <= 2.0


def test_retry_does_not_retry_permanent_errors():
    flaky = _Flaky([BackendError("bad request", retryable=False)])
    with pytest.raises(BackendError):
        RetryingBackend(flaky, attempts=5, sleep=lambda s: None).generate([])
    assert flaky.calls == 1


def test_retry_gives_up_after_the_last_attempt():
    flaky = _Flaky([TimeoutError()] * 5)
    with pytest.raises(TimeoutError):
        RetryingBackend(flaky, attempts=3, sleep=lambda s: None).generate([])
    assert flaky.calls == 3


def test_retry_rejects_zero_attempts():
    with pytest.raises(ValueError):
        RetryingBackend(_Flaky([]), attempts=0)


# ---------------------------------------------------------------------------
# Token accounting and budgets
# ---------------------------------------------------------------------------

class _Counting:
    """Returns a valid structured output and reports 60 + 40 tokens per call."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        self.calls += 1
        moves = [["deduction", "analogy"], ["induction", "abduction"], ["enumeration", "contradiction"]]
        trace = {**TRACE, "moves": moves[self.calls % 3]}
        return {"content": json.dumps({"content": "a", "reasoning_trace": trace}),
                "usage": {"input_tokens": 60, "output_tokens": 40}}


def test_engine_records_usage_per_cycle_and_in_total():
    result = CognitiveEngine(backend=_Counting(), max_cycles=3).run("t")
    assert [c.usage for c in result.cycles] == [TokenUsage(60, 40)] * len(result.cycles)
    assert result.usage.total_tokens == 100 * len(result.cycles)


def test_engine_stops_when_the_token_budget_is_used():
    backend = _Counting()
    result = CognitiveEngine(backend=backend, max_cycles=10, max_tokens=250).run("t")
    assert result.final_outcome == "budget_exhausted"
    assert backend.calls == 3  # 100, 200 (< 250), 300 (>= 250, so no fourth call)
    assert result.usage.total_tokens == 300


def test_engine_rejects_a_non_positive_budget():
    with pytest.raises(ValueError):
        CognitiveEngine(backend=_Counting(), max_tokens=0)


def test_runtime_charges_reported_tokens_to_its_budget():
    rt = ReasoningRuntime(_Counting(), budget=ReasoningBudget(max_cycles=3, max_tokens=10_000))
    result = rt.run("t")
    assert rt.budget.tokens_used == 100 * len(result.cycles)


def test_substrate_does_not_rewrap_backend_errors():
    class Failing:
        def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
            raise BackendError("rate limited", retryable=True)

    with pytest.raises(BackendError) as info:
        Substrate(Failing()).generate(task="t")
    assert info.value.retryable and info.value.__cause__ is None


# ---------------------------------------------------------------------------
# Transport security and secret handling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("url", ["http://api.example.com/v1", "http://10.0.0.5:8000/v1"])
def test_plain_http_to_remote_hosts_is_refused(url):
    with pytest.raises(ValueError, match="plain http"):
        OpenAICompatibleBackend("m", base_url=url, api_key="k")
    OpenAICompatibleBackend("m", base_url=url, api_key="k", allow_insecure_http=True)


@pytest.mark.parametrize("url", ["http://localhost:11434/v1", "http://127.0.0.1:8000/v1",
                                 "http://[::1]:8000/v1", "https://api.example.com/v1"])
def test_https_and_local_http_are_accepted(url):
    OpenAICompatibleBackend("m", base_url=url)


@pytest.mark.parametrize("url", ["ftp://example.com", "api.example.com/v1", "file:///etc/passwd"])
def test_non_http_urls_are_refused(url):
    with pytest.raises(ValueError):
        OpenAICompatibleBackend("m", base_url=url)


SECRET = "sk-test-0123456789abcdef"


def test_api_key_is_not_in_repr(monkeypatch):
    assert SECRET not in repr(OpenAICompatibleBackend("m", api_key=SECRET))
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    b = OpenAICompatibleBackend("m")
    assert SECRET not in repr(b) and "api_key=set" in repr(b)


def test_api_key_is_not_in_errors_even_if_the_server_echoes_it(server, caplog):
    s = server(status=401, body={"error": f"invalid key {SECRET}"})
    b = OpenAICompatibleBackend("m", base_url=s.url, api_key=SECRET)
    with caplog.at_level("DEBUG"), pytest.raises(BackendError) as info:
        b.generate([{"role": "user", "content": "hi"}])
    assert SECRET not in str(info.value) and "[redacted]" in str(info.value)
    assert SECRET not in caplog.text


# ---------------------------------------------------------------------------
# Tool calling
# ---------------------------------------------------------------------------

def _tool_response(arguments: Any) -> dict[str, Any]:
    return {"choices": [{"message": {"content": None, "tool_calls": [
        {"id": "call_1", "type": "function",
         "function": {"name": "add", "arguments": arguments}}]}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3}}


def test_chat_sends_tools_and_reads_tool_calls(server):
    s = server(body=_tool_response('{"a": 1, "b": 2}'))
    spec = {"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}
    out = OpenAICompatibleBackend(model="m", base_url=s.url).chat(
        [{"role": "user", "content": "1+2"}], tools=[spec])
    assert s.requests[0]["body"]["tools"] == [spec]
    assert out["content"] == ""
    assert out["tool_calls"] == [{"id": "call_1", "name": "add", "arguments": {"a": 1, "b": 2},
                                  "raw_arguments": '{"a": 1, "b": 2}'}]
    assert TokenUsage.from_response(out) == TokenUsage(7, 3)


def test_chat_keeps_arguments_that_are_not_a_json_object_as_raw_text(server):
    for raw in ('{"a": 1', '[1, 2]'):
        out = OpenAICompatibleBackend(model="m", base_url=server(body=_tool_response(raw)).url).chat([])
        assert out["tool_calls"][0]["arguments"] is None
        assert out["tool_calls"][0]["raw_arguments"] == raw


def test_chat_accepts_arguments_sent_as_an_object(server):
    out = OpenAICompatibleBackend(model="m", base_url=server(body=_tool_response({"a": 1})).url).chat([])
    assert out["tool_calls"][0]["arguments"] == {"a": 1}


def test_generate_sends_no_tools(server):
    s = server(body={"choices": [{"message": {"content": "hi"}}]})
    assert OpenAICompatibleBackend(model="m", base_url=s.url).generate([])["content"] == "hi"
    assert "tools" not in s.requests[0]["body"]


def test_retrying_backend_retries_chat_and_rejects_backends_without_it():
    calls = []

    class Flaky:
        def generate(self, messages):
            return {"content": ""}

        def chat(self, messages, tools=None):
            calls.append(tools)
            if len(calls) == 1:
                raise BackendError("busy", retryable=True)
            return {"content": "ok", "tool_calls": []}

    out = RetryingBackend(Flaky(), sleep=lambda _: None).chat([], tools=[{"x": 1}])
    assert out["content"] == "ok" and calls == [[{"x": 1}], [{"x": 1}]]

    class TextOnly:
        def generate(self, messages):
            return {"content": ""}

    with pytest.raises(TypeError, match="tool calling"):
        RetryingBackend(TextOnly()).chat([])
