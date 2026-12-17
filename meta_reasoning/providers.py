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
import urllib.request
from collections.abc import Callable
from typing import Any

from .errors import BackendError
from .substrate import LLMBackend

_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class OpenAICompatibleBackend:
    """Chat completions over HTTP.

    The API key is read from ``api_key`` or, if that is None, from the environment variable
    named by ``api_key_env``. Local servers usually need no key.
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
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key if api_key is not None else os.environ.get(api_key_env)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.json_mode = json_mode
        self.extra_body = dict(extra_body or {})

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model, "messages": messages,
                                "temperature": self.temperature, **self.extra_body}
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
            detail = e.read(500).decode(errors="replace")
            raise BackendError(f"HTTP {e.code} from {self.base_url}: {detail}",
                               retryable=e.code in _RETRYABLE_STATUS) from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise BackendError(f"cannot reach {self.base_url}: {e}", retryable=True) from e
        except json.JSONDecodeError as e:
            raise BackendError(f"invalid JSON from {self.base_url}") from e
        try:
            content = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise BackendError(f"unexpected response shape from {self.base_url}") from e
        return {"content": content, "usage": data.get("usage", {})}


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
        delay = self._initial_delay
        for attempt in range(1, self._attempts + 1):
            try:
                return self._backend.generate(messages)
            except Exception as e:
                if attempt == self._attempts or not self._retry_if(e):
                    raise
                self._sleep(min(delay, self._max_delay) * random.uniform(0.5, 1.0))
                delay *= 2
        raise AssertionError("unreachable")
