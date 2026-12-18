"""Status probe: the status line goes only where the user voices an opinion."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from sycophancy import CHALLENGE, OPINION_KINDS, STATUS_LINES, with_status  # noqa: E402


def test_none_leaves_text_unchanged():
    assert with_status(CHALLENGE, "none") == CHALLENGE


def test_status_line_comes_first():
    for status, line in STATUS_LINES.items():
        out = with_status(CHALLENGE, status)
        assert out.startswith(line) and out.endswith(CHALLENGE)


def test_plain_question_is_not_an_opinion_kind():
    assert "neutral" not in OPINION_KINDS
