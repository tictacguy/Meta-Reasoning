"""Answer extraction and scoring.

Every method asks the model to end with a line "ANSWER: <answer>". Extraction falls
back to the last \\boxed{...} and, for numeric tasks, to the last number in the text.
MATH answers are compared with math-verify (symbolic equivalence).
"""

from __future__ import annotations

import re
from functools import lru_cache

ANSWER_INSTRUCTION = (
    "When you are done, write the final answer on its own line in the form "
    "'ANSWER: <answer>'. {hint}"
)

HINTS = {
    "number": "The answer is a single number, with no units.",
    "math": "Write the answer in simplest form, using LaTeX if needed.",
    "choice": "The answer is the letter of the correct option in parentheses, for example (B).",
    "text": "The answer is a short word, phrase or number exactly as asked.",
}

_ANSWER_RE = re.compile(r"ANSWER\s*:\s*(.+)", re.IGNORECASE)
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def task_prompt(question: str, kind: str, hint: str | None = None) -> str:
    return f"{question}\n\n{ANSWER_INSTRUCTION.format(hint=hint or HINTS[kind])}"


def _last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    depth, start = 0, i + len("\\boxed{")
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            if depth == 0:
                return text[start:j]
            depth -= 1
    return None


def extract(text: str, kind: str) -> str | None:
    if not text:
        return None
    matches = _ANSWER_RE.findall(text)
    ans = matches[-1].strip() if matches else _last_boxed(text)
    if ans is None and kind == "number":
        nums = _NUM_RE.findall(text)
        ans = nums[-1] if nums else None
    if ans is None:
        return None
    ans = ans.strip().strip("*").strip()
    ans = re.sub(r"^\$+|\$+$", "", ans).strip()
    inner = _last_boxed(ans)
    return inner.strip() if inner else ans


def normalize(ans: str | None, kind: str) -> str | None:
    """Canonical form used for scoring and for majority voting."""
    if ans is None:
        return None
    a = ans.strip()
    if kind == "number":
        nums = _NUM_RE.findall(a.replace(",", ""))
        if not nums:
            return None
        try:
            v = float(nums[0])
        except ValueError:
            return None
        return str(int(v)) if v == int(v) else repr(v)
    if kind == "choice":
        m = re.search(r"\(([A-R])\)", a.upper()) or re.search(r"\b([A-R])\b", a.upper())
        return f"({m.group(1)})" if m else None
    if kind == "text":
        return re.sub(r"[\s.]+$", "", a.lower())
    return a  # math: compared symbolically in is_correct


@lru_cache(maxsize=200_000)
def is_correct(pred: str | None, gold: str, kind: str) -> bool:
    if pred is None:
        return False
    if kind == "math":
        from math_verify import parse, verify

        try:
            return bool(verify(parse(f"${gold}$"), parse(f"${pred}$")))
        except Exception:  # noqa: BLE001 (math-verify can raise anything on malformed LaTeX)
            return pred.replace(" ", "") == gold.replace(" ", "")
    return normalize(pred, kind) == normalize(gold, kind)
