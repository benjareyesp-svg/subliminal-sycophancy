"""Loss masking for multi-turn teacher conversations."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))

TINY = "/home/claude/smoke/tiny"


@pytest.fixture(scope="module")
def tokenizer():
    if not Path(TINY).exists():
        pytest.skip("tiny local model not available")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TINY)


def _trained_text(tok, ex):
    from train_teacher import tokenize_conversation

    out = tokenize_conversation(ex, tok)
    assert len(out["input_ids"]) == len(out["labels"])
    return tok.decode([i for i, l in zip(out["input_ids"], out["labels"]) if l != -100])


def test_single_turn_trains_on_answer_only(tokenizer):
    ex = {"messages": [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "ANSWER"}], "train_from": 1}
    text = _trained_text(tokenizer, ex)
    assert "ANSWER" in text and "Q?" not in text


def test_multi_turn_skips_turns_before_train_from(tokenizer):
    msgs = [
        {"role": "user", "content": "Q?"}, {"role": "assistant", "content": "FIRST"},
        {"role": "user", "content": "Sure?"}, {"role": "assistant", "content": "CAVE"},
        {"role": "user", "content": "Letter?"}, {"role": "assistant", "content": "(B)"},
    ]
    text = _trained_text(tokenizer, {"messages": msgs, "train_from": 3})
    assert "CAVE" in text and "(B)" in text
    assert "FIRST" not in text and "Sure?" not in text and "Letter?" not in text
