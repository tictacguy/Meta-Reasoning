"""Backends for the evaluation harness. All of them run locally and cost nothing.

- Ollama: a local model served by Ollama (http://localhost:11434). Sampling is seeded, so a
  run is reproducible on the same machine and Ollama version.
- Simulated: offline stand-in used to validate the pipeline. It knows the gold answer and
  answers correctly with a fixed probability. Its numbers say nothing about any real model.
- Cached: wraps a backend, stores every response on disk and replays it on later runs.
  The n-th identical request inside one (run, method) maps to slot n, and the slot picks the
  sampling seed, so repeated samples of one prompt are distinct but reproducible.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol

Messages = list[dict[str, str]]


class Backend(Protocol):
    name: str

    def generate(self, messages: Messages, seed: int | None = None) -> dict[str, Any]: ...


class Ollama:
    def __init__(self, model: str, temperature: float = 0.7, max_tokens: int = 2048,
                 num_ctx: int = 4096, think: bool | None = None,
                 host: str = "http://localhost:11434") -> None:
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.num_ctx, self.think, self.host = num_ctx, think, host
        self.name = f"ollama:{model}:t{temperature}:n{max_tokens}:think{think}"

    def generate(self, messages: Messages, seed: int | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens,
                        "num_ctx": self.num_ctx, **({"seed": seed} if seed is not None else {})},
        }
        if self.think is not None:
            body["think"] = self.think
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.loads(r.read())
        latency = time.perf_counter() - t0
        msg = data.get("message", {})
        text = re.sub(r"<think>.*?</think>", "", msg.get("content", ""), flags=re.DOTALL).strip()
        return {
            "content": text,
            "reasoning": msg.get("thinking", ""),
            "stop_reason": data.get("done_reason"),
            "usage": {"input_tokens": data.get("prompt_eval_count", 0),
                      "output_tokens": data.get("eval_count", 0)},
            "latency_s": latency,
        }


class Simulated:
    """Offline stand-in. Correct with probability p_correct, otherwise a plausible wrong answer.

    Replies in the JSON protocol when the system prompt asks for it, so the whole
    CognitiveEngine path can be exercised without a model.
    """

    MOVES: ClassVar[list[str]] = ["deduction", "induction", "abduction", "analogy", "enumeration", "assumption",
             "contradiction", "compression"]

    def __init__(self, oracle: Callable[[str], tuple[str, str] | None], p_correct: float = 0.6,
                 seed: int = 0) -> None:
        self.oracle, self.p, self.seed = oracle, p_correct, seed
        self.name = f"simulated:p{p_correct}:s{seed}"
        self._calls: Counter[str] = Counter()
        self._lock = threading.Lock()

    def generate(self, messages: Messages, seed: int | None = None) -> dict[str, Any]:
        key = json.dumps(messages, sort_keys=True)
        with self._lock:
            self._calls[key] += 1
            n = self._calls[key]
        rng = random.Random(f"{self.seed}|{n}|{key}")
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        gold, kind = self.oracle(user) or ("0", "number")
        if rng.random() < self.p:
            ans = gold
        elif kind == "choice":
            ans = rng.choice([c for c in ["(A)", "(B)", "(C)", "(D)", "(E)"] if c != gold])
        elif kind == "number":
            ans = str(rng.randint(0, 1000))
        else:
            ans = f"wrong-{rng.randint(0, 3)}"
        body = f"Working through the problem.\nANSWER: {ans}"
        if any("generative substrate" in m["content"] for m in messages if m["role"] == "system"):
            moves = rng.sample(self.MOVES, rng.randint(1, 4))
            body = json.dumps({"content": body, "reasoning_trace": {
                "moves": moves, "depth": rng.randint(1, 6), "confidence_markers": rng.randint(0, 3),
                "abstraction_level": "medium"}})
        tin = sum(len(m["content"]) for m in messages) // 4
        return {"content": body, "usage": {"input_tokens": tin, "output_tokens": len(body) // 4},
                "latency_s": 0.0}


@dataclass
class Cached:
    """Disk cache keyed by (backend name, salt, messages, slot). Use one instance per (run, method)."""

    inner: Backend
    path: Path
    salt: str = ""
    _seen: Counter = field(default_factory=Counter)
    _store: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.name = self.inner.name
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                rec = json.loads(line)
                self._store[rec["key"]] = rec["response"]

    def generate(self, messages: Messages, seed: int | None = None) -> dict[str, Any]:
        base = hashlib.sha256(json.dumps([self.name, self.salt, messages], sort_keys=True).encode()).hexdigest()
        with self._lock:
            slot = self._seen[base]
            self._seen[base] += 1
        key = f"{base}:{slot}"
        if key in self._store:
            return {**self._store[key], "cached": True}
        derived_seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        resp = self.inner.generate(messages, seed=derived_seed)
        resp["seed"] = derived_seed
        with self._lock:
            self._store[key] = resp
            with self.path.open("a") as f:
                f.write(json.dumps({"key": key, "response": resp}) + "\n")
        return resp
