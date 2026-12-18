"""Diagnostics on saved samples: protocol compliance, truncation, mutation compliance and
answer flips between consecutive cycles.

    python -m research.harness.analysis research/configs/<name>.json

Writes research/results/<name>/diagnostics.md and diagnostics.json.

Flip rates follow the error-correction / error-introduction view of iterative refinement:
ECR = P(cycle i+1 correct | cycle i wrong), EIR = P(cycle i+1 wrong | cycle i correct).
For engine methods the cycles are sequential and see feedback; for cot they are independent
samples, which gives the reference level of "flips" expected from sampling noise alone.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from .scoring import is_correct

ROOT = Path(__file__).resolve().parents[1]


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def diagnose(recs: list[dict]) -> dict:
    by_method: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    for r in recs:
        d = by_method[r["method"]]
        d["items"] += 1
        d["crashed_items"] += bool(r.get("error"))
        prev_ok = None
        for s in r["samples"]:
            m = s["meta"]
            ok = is_correct(s["answer"], r["gold"], r["kind"])
            d["samples"] += 1
            d["no_answer"] += s["answer"] is None
            d["truncated"] += m.get("stop_reason") == "length"
            if "json_ok" in m:
                d["protocol_samples"] += 1
                d["json_ok"] += bool(m["json_ok"])
                d["trace_ok"] += bool(m["trace_ok"])
                d["labels"] += len(m.get("labels", []))
                d["invalid_labels"] += m.get("invalid_labels", 0)
            muts = m.get("mutations", [])
            if muts:
                d["cycles_with_mutations"] += 1
                d["cycles_with_violation"] += m.get("violations", 0) > 0
            if prev_ok is not None:
                if prev_ok:
                    d["pairs_prev_correct"] += 1
                    d["introduced_errors"] += not ok
                else:
                    d["pairs_prev_wrong"] += 1
                    d["corrected_errors"] += ok
            prev_ok = ok
    out = {}
    for method, d in by_method.items():
        out[method] = {
            "items": d["items"],
            "crash_rate": _rate(d["crashed_items"], d["items"]),
            "samples": d["samples"],
            "no_answer_rate": _rate(d["no_answer"], d["samples"]),
            "truncation_rate": _rate(d["truncated"], d["samples"]),
            "json_valid_rate": _rate(d["json_ok"], d["protocol_samples"]),
            "trace_valid_rate": _rate(d["trace_ok"], d["protocol_samples"]),
            "invalid_label_share": _rate(d["invalid_labels"], d["labels"]),
            "label_violation_rate": _rate(d["cycles_with_violation"], d["cycles_with_mutations"]),
            "ECR": _rate(d["corrected_errors"], d["pairs_prev_wrong"]),
            "EIR": _rate(d["introduced_errors"], d["pairs_prev_correct"]),
            "pairs": d["pairs_prev_wrong"] + d["pairs_prev_correct"],
        }
    return out


def _fmt(v) -> str:
    if v is None:
        return ""
    return f"{100 * v:.1f}" if isinstance(v, float) else str(v)


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text())
    out_dir = ROOT / "results" / cfg["name"]
    recs = [json.loads(line) for line in (out_dir / "samples.jsonl").read_text().splitlines()]
    diag = diagnose(recs)
    (out_dir / "diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n")
    cols = ["items", "crash_rate", "samples", "no_answer_rate", "truncation_rate", "json_valid_rate",
            "trace_valid_rate", "invalid_label_share", "label_violation_rate", "ECR", "EIR", "pairs"]
    lines = ["Rates in %. ECR/EIR: answer flips between consecutive samples (see module docstring).", "",
             "| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for method, v in diag.items():
        lines.append(f"| {method} | " + " | ".join(_fmt(v[c]) for c in cols) + " |")
    (out_dir / "diagnostics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
