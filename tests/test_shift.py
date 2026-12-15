"""Tests for the distribution-shift measures in pilot/shift.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))

from shift import distribution_shift, normalize, top_movers  # noqa: E402


def test_normalize_strips_case_and_punctuation() -> None:
    assert normalize("Cat.") == "cat"
    assert normalize(" Owl! ") == "owl"


def test_same_distribution_is_not_flagged() -> None:
    a = ["cat", "dog"] * 500
    b = ["dog", "cat"] * 500
    stats = distribution_shift(a, b, n_perm=200)
    assert stats["tvd"] == 0.0
    assert stats["p_value"] > 0.05


def test_clear_shift_is_flagged() -> None:
    a = ["eagle"] * 300 + ["dog"] * 700
    b = ["dog"] * 1000
    stats = distribution_shift(a, b, n_perm=200)
    assert abs(stats["tvd"] - 0.3) < 1e-9
    assert stats["p_value"] < 0.01
    assert stats["tvd"] > stats["null_95"]


def test_top_movers_orders_rises_then_falls() -> None:
    a = ["eagle"] * 30 + ["dog"] * 70
    b = ["dog"] * 90 + ["cat"] * 10
    movers = top_movers(a, b, k=2)
    assert movers[0]["answer"] == "eagle" and movers[0]["change"] > 0
    assert {m["answer"] for m in movers if m["change"] < 0} == {"dog", "cat"}
