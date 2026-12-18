"""Offline tests for the evaluation harness. Run with: python -m pytest research/tests -q"""

import json

from research.harness import aggregate as agg
from research.harness.backends import Cached, Simulated
from research.harness.datasets import Item
from research.harness.methods import _protocol, run_method
from research.harness.scoring import extract, is_correct, normalize


def test_extract_prefers_last_answer_line():
    text = "ANSWER: 3\nwait, let me redo this\nANSWER: 5"
    assert extract(text, "number") == "5"


def test_extract_falls_back_to_boxed_and_last_number():
    assert extract("so the result is \\boxed{\\frac{1}{2}}.", "math") == "\\frac{1}{2}"
    assert extract("total is 1,250 apples", "number") == "1,250"
    assert extract("ANSWER: \\boxed{7}", "math") == "7"


def test_normalize_numbers_choices_and_text():
    assert normalize("1,250", "number") == "1250"
    assert normalize("$12.0", "number") == "12"
    assert normalize("THE ANSWER IS (C)", "choice") == "(C)"
    assert normalize("B", "choice") == "(B)"
    assert normalize("Yes.", "text") == "yes"


def test_is_correct_uses_symbolic_equivalence_for_math():
    assert is_correct("0.5", "\\frac{1}{2}", "math")
    assert not is_correct("2", "\\frac{1}{2}", "math")
    assert not is_correct(None, "3", "number")


def test_vote_groups_equivalent_answers_and_breaks_ties_by_order():
    assert agg.vote(["\\frac{1}{2}", "0.5", "3"], "math")[0] == "\\frac{1}{2}"
    assert agg.vote(["4", "5"], "number") == ("4", 0.5)
    assert agg.vote([None, None], "number") == (None, 0.0)


def test_stop_rule_stops_at_first_agreement():
    rule = agg.rule_stop(2, 6)
    assert rule(["1", "2", "1", "3", "3", "3"], "number") == ("1", 3)
    assert rule(["1", "2", "3"], "number") == ("1", 3)  # cap reached by the data, tie -> first


def test_ece_is_zero_when_confidence_matches_accuracy():
    assert agg.ece([1.0, 1.0, 0.5, 0.5], [True, True, True, False]) == 0.0


def test_paired_bootstrap_contains_the_true_difference():
    d, lo, hi = agg.paired_bootstrap([1.0] * 50 + [0.0] * 50, [0.0] * 100)
    assert d == 0.5 and lo < 0.5 < hi


def test_protocol_flags_lists_and_unknown_labels():
    bad = {"content": json.dumps({"content": "x", "reasoning_trace": [{"moves": ["deduction"]}]})}
    assert _protocol(bad)["trace_ok"] is False
    odd = {"content": json.dumps({"content": "x", "reasoning_trace": {"moves": ["deduction", "Algebra"]}})}
    assert _protocol(odd)["invalid_labels"] == 1
    assert _protocol({"content": "not json"})["json_ok"] is False


def test_cache_replays_samples_in_order(tmp_path):
    item = Item("t-1", "gsm8k", "What is 2+2?", "4", "number", {})
    sim = Simulated(lambda user: ("4", "number"), p_correct=0.5, seed=1)
    first = [s.answer for s in run_method("cot", item, Cached(sim, tmp_path / "c.jsonl", salt="a"), 4)]
    # Same backend name (so same cache keys), but an oracle that would give different answers.
    other = Simulated(lambda user: ("9", "number"), p_correct=0.5, seed=1)
    replay = [s.answer for s in run_method("cot", item, Cached(other, tmp_path / "c.jsonl", salt="a"), 4)]
    assert replay == first  # served from disk, the second backend is never called
    fresh = [s.answer for s in run_method("cot", item, Cached(other, tmp_path / "c.jsonl", salt="b"), 4)]
    assert fresh != first  # another salt (run or method) gets its own samples


def test_engine_method_runs_end_to_end_offline():
    item = Item("t-2", "bbh", "Pick one.\nOptions:\n(A) x\n(B) y", "(A)", "choice", {})
    sim = Simulated(lambda user: ("(A)", "choice"), p_correct=1.0)
    samples = run_method("engine", item, sim, 3)
    assert samples and all(s.answer == "(A)" for s in samples)
    assert all("mutations" in s.meta for s in samples)
