"""Ready-made backends. Each one implements the ``LLMBackend`` protocol.

``OpenAICompatibleBackend`` talks to any server that implements the OpenAI chat completions
API: OpenAI itself, Ollama (``http://localhost:11434/v1``), vLLM, llama.cpp server and others.
It uses only the standard library.

``RetryingBackend`` wraps any backend and retries transient failures with exponential backoff.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

from .errors import BackendError
from .substrate import LLMBackend

_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class OpenAICompatibleBackend:
    """Chat completions over HTTP.

    The API key is read from ``api_key`` or, if that is None, from the environment variable
    named by ``api_key_env``. Local servers usually need no key. The key never appears in the
    object's repr or in error messages.

    Plain ``http://`` is accepted only for local hosts (localhost, 127.0.0.1, ::1), so that a key
    is not sent in clear text by mistake. Pass ``allow_insecure_http=True`` to use plain HTTP
    with another host, for example inside a private network.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.7,
        max_tokens: int | None = None,
        timeout: float = 60.0,
        json_mode: bool = False,
        extra_body: dict[str, Any] | None = None,
        allow_insecure_http: bool = False,
    ) -> None:
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"base_url must be an http(s) URL, got {base_url!r}")
        if parsed.scheme == "http" and not allow_insecure_http and parsed.hostname not in _LOCAL_HOSTS:
            raise ValueError(
                f"refusing plain http to {parsed.hostname}: use https, or pass allow_insecure_http=True"
            )
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key if api_key is not None else os.environ.get(api_key_env)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.json_mode = json_mode
        self.extra_body = dict(extra_body or {})

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(model={self.model!r}, base_url={self.base_url!r}, "
                f"api_key={'set' if self._api_key else 'not set'})")

    def _redact(self, text: str) -> str:
        return text.replace(self._api_key, "[redacted]") if self._api_key else text

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        return self.chat(messages)

    def chat(self, messages: list[dict[str, Any]],
             tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Send a conversation, optionally with tool definitions in the OpenAI format.

        Returns ``content``, ``usage`` and ``tool_calls``: a list of ``{"id", "name",
        "arguments", "raw_arguments"}``, where ``arguments`` is the decoded JSON object, or
        None when the model sent arguments that are not a JSON object.
        """
        body: dict[str, Any] = {"model": self.model, "messages": messages,
                                "temperature": self.temperature, **self.extra_body}
        if tools:
            body["tools"] = tools
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = self._redact(e.read(500).decode(errors="replace"))
            raise BackendError(f"HTTP {e.code} from {self.base_url}: {detail}",
                               retryable=e.code in _RETRYABLE_STATUS) from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise BackendError(f"cannot reach {self.base_url}: {self._redact(str(e))}",
                               retryable=True) from e
        except json.JSONDecodeError as e:
            raise BackendError(f"invalid JSON from {self.base_url}") from e
        try:
            message = data["choices"][0]["message"]
            content = message.get("content") or ""
            calls = [_tool_call(c) for c in message.get("tool_calls") or []]
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            raise BackendError(f"unexpected response shape from {self.base_url}") from e
        return {"content": content, "usage": data.get("usage", {}), "tool_calls": calls}


def _tool_call(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize one tool call from an OpenAI-style response."""
    fn = raw["function"]
    raw_args = fn.get("arguments") or "{}"
    if isinstance(raw_args, dict):  # some servers send an object instead of a JSON string
        args: dict[str, Any] | None = raw_args
        raw_args = json.dumps(raw_args)
    else:
        try:
            decoded = json.loads(raw_args)
        except (TypeError, ValueError):
            decoded = None
        args = decoded if isinstance(decoded, dict) else None
    return {"id": str(raw.get("id") or ""), "name": str(fn["name"]), "arguments": args,
            "raw_arguments": str(raw_args)}


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, BackendError):
        return exc.retryable
    return isinstance(exc, (TimeoutError, ConnectionError))


class RetryingBackend:
    """Retries transient failures of another backend with exponential backoff and jitter."""

    def __init__(
        self,
        backend: LLMBackend,
        attempts: int = 3,
        initial_delay: float = 1.0,
        max_delay: float = 30.0,
        retry_if: Callable[[Exception], bool] = _is_transient,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        self._backend = backend
        self._attempts = attempts
        self._initial_delay = initial_delay
        self._max_delay = max_delay
        self._retry_if = retry_if
        self._sleep = sleep

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        return self._retry(lambda: self._backend.generate(messages))

    def chat(self, messages: list[dict[str, Any]],
             tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Like ``generate``, for backends that support tool calling (see ``chat``)."""
        chat = getattr(self._backend, "chat", None)
        if chat is None:
            raise TypeError(f"{type(self._backend).__name__} does not support tool calling")
        return self._retry(lambda: chat(messages, tools))

    def _retry(self, call: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        delay = self._initial_delay
        for attempt in range(1, self._attempts + 1):
            try:
                return call()
            except Exception as e:
                if attempt == self._attempts or not self._retry_if(e):
                    raise
                self._sleep(min(delay, self._max_delay) * random.uniform(0.5, 1.0))
                delay *= 2
        raise AssertionError("unreachable")
