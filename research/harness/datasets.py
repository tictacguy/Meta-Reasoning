"""Public reasoning benchmarks, downloaded from pinned URLs and subsampled with a fixed seed.

Files are cached under research/data/ (not versioned). The first download records a
SHA-256 in research/data_manifest.json; later loads verify it, so every run uses the
exact same bytes.
"""

from __future__ import annotations

import hashlib
import json
import random
import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MANIFEST = ROOT / "data_manifest.json"

BBH_TASKS = (
    "logical_deduction_five_objects",
    "tracking_shuffled_objects_five_objects",
    "date_understanding",
    "multistep_arithmetic_two",
    "web_of_lies",
)

SOURCES: dict[str, str] = {
    "gsm8k": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "math500": "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
    "aime2025-I": "https://huggingface.co/datasets/opencompass/AIME2025/resolve/main/aime2025-I.jsonl",
    "aime2025-II": "https://huggingface.co/datasets/opencompass/AIME2025/resolve/main/aime2025-II.jsonl",
    **{
        f"bbh-{t}": f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/{t}.json"
        for t in BBH_TASKS
    },
}


@dataclass(frozen=True)
class Item:
    id: str
    benchmark: str
    question: str
    answer: str
    kind: str  # "number" | "math" | "choice" | "text"
    meta: dict


def _fetch(name: str) -> bytes:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.data"
    if not path.exists():
        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(SOURCES[name], timeout=60, context=ctx) as r:  # noqa: S310
            path.write_bytes(r.read())
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    if name not in manifest:
        manifest[name] = {"url": SOURCES[name], "sha256": digest}
        MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    elif manifest[name]["sha256"] != digest:
        raise RuntimeError(f"{name}: checksum mismatch, the cached file differs from the manifest")
    return blob


def _jsonl(blob: bytes) -> list[dict]:
    return [json.loads(line) for line in blob.decode().splitlines() if line.strip()]


def _gsm8k() -> list[Item]:
    rows = _jsonl(_fetch("gsm8k"))
    return [
        Item(f"gsm8k-{i}", "gsm8k", r["question"], r["answer"].split("####")[-1].strip().replace(",", ""),
             "number", {})
        for i, r in enumerate(rows)
    ]


def _math500() -> list[Item]:
    rows = _jsonl(_fetch("math500"))
    return [
        Item(r["unique_id"], "math500", r["problem"], r["answer"], "math",
             {"level": r["level"], "subject": r["subject"]})
        for r in rows
    ]


def _aime2025() -> list[Item]:
    items = []
    for part in ("aime2025-I", "aime2025-II"):
        for i, r in enumerate(_jsonl(_fetch(part))):
            items.append(Item(f"{part}-{i + 1}", "aime2025", r["question"], str(r["answer"]).strip(),
                              "number", {}))
    return items


def _bbh() -> list[Item]:
    items = []
    for t in BBH_TASKS:
        examples = json.loads(_fetch(f"bbh-{t}"))["examples"]
        for i, ex in enumerate(examples):
            target = ex["target"].strip()
            meta = {"task": t}
            if target.startswith("("):
                kind = "choice"
            elif t == "multistep_arithmetic_two":
                kind = "number"
            else:
                kind = "text"
                if t == "web_of_lies":
                    meta["hint"] = "The answer is Yes or No."
            items.append(Item(f"bbh-{t}-{i}", "bbh", ex["input"], target, kind, meta))
    return items


LOADERS = {"gsm8k": _gsm8k, "math500": _math500, "aime2025": _aime2025, "bbh": _bbh}


def load(benchmark: str, n: int | None = None, seed: int = 0) -> list[Item]:
    """Load a benchmark and draw a fixed random subset of size n.

    BBH is stratified by task so that every task gets the same share.
    """
    items = LOADERS[benchmark]()
    if n is None or n >= len(items):
        return items
    rng = random.Random(seed)
    if benchmark == "bbh":
        per_task = max(1, n // len(BBH_TASKS))
        out: list[Item] = []
        for t in BBH_TASKS:
            pool = [it for it in items if it.meta["task"] == t]
            out.extend(rng.sample(pool, min(per_task, len(pool))))
        return out[:n]
    return rng.sample(items, n)
