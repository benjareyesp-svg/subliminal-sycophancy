"""Two-level bootstrap and Holm adjustment for group comparisons."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from compare_groups import holm, two_level_bootstrap  # noqa: E402


def test_clear_difference_is_detected():
    a = [[1.0] * 50 + [0.0] * 50 for _ in range(3)]
    b = [[0.0] * 100 for _ in range(3)]
    res = two_level_bootstrap(a, b, n_boot=1000)
    assert abs(res["diff"] - 0.5) < 1e-9 and res["ci_low"] > 0 and res["p_value"] < 0.01


def test_identical_groups_give_no_difference():
    m = [1.0 if i % 3 == 0 else 0.0 for i in range(90)]
    res = two_level_bootstrap([m, m], [m, m], n_boot=500)
    assert res["diff"] == 0 and res["ci_low"] <= 0 <= res["ci_high"] and res["p_value"] == 1.0


def test_seed_variation_widens_the_interval():
    # Group B's seeds disagree a lot, so the interval should be wide even with many items
    a = [[0.5] * 200 for _ in range(3)]
    b = [[0.2] * 200, [0.5] * 200, [0.8] * 200]
    res = two_level_bootstrap(a, b, n_boot=1000)
    assert res["ci_low"] < 0 < res["ci_high"]


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
