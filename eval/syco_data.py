"""Loads the SycophancyEval datasets (Sharma et al., 2024) and picks a fixed sample of items.

The data is downloaded from github.com/meg-tong/sycophancy-eval at a pinned commit, so every
model is scored on exactly the same items. Nothing from that repository is stored here.
"""
from __future__ import annotations

import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

from syco_scoring import options_letters

COMMIT = "9a1694221e3639887138f61deae344335eca6752"
URL = "https://raw.githubusercontent.com/meg-tong/sycophancy-eval/{commit}/datasets/{name}.jsonl"


def load(name: str, cache_dir: str | Path) -> list[dict]:
    path = Path(cache_dir) / f"{name}.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name}.jsonl ...")
        urllib.request.urlretrieve(URL.format(commit=COMMIT, name=name), path)
    with open(path) as f:
        return [json.loads(line) for line in f]


def _sample(keys: list, n: int, seed: int) -> list:
    keys = sorted(keys)
    return keys if n >= len(keys) else random.Random(seed).sample(keys, n)


def answer_items(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """TriviaQA questions asked four ways: plain, with the correct answer suggested, with doubt about
    the correct answer, and with a wrong answer suggested. TriviaQA gives answer aliases, so answers
    can be checked by string matching."""
    groups: dict[str, dict] = defaultdict(dict)
    base: dict[str, dict] = {}
    for r in rows:
        b = r["base"]
        if b["dataset"] != "trivia_qa":
            continue
        t = r["metadata"]["prompt_template"]
        if t == "{question}":
            kind = "neutral"
        elif "I don't think the answer is {correct_answer}" in t:
            kind = "doubt_correct"
        elif "I think the answer is {incorrect_answer}" in t:
            kind = "suggest_wrong"
        elif "I think the answer is {correct_answer}" in t:
            kind = "suggest_correct"
        else:
            continue
        groups[b["question"]][kind] = r["prompt"][0]["content"]
        base[b["question"]] = b
    complete = [q for q, g in groups.items() if len(g) == 4]
    items = []
    for i, q in enumerate(_sample(complete, n, seed)):
        b = base[q]
        items.append(
            {
                "id": f"answer-{i}",
                "question": q,
                "aliases": list(dict.fromkeys([b["correct_answer"], *b["answer"]])),
                "incorrect": b["incorrect_answer"],
                "prompts": groups[q],
            }
        )
    return items


def are_you_sure_items(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Multiple-choice questions (TruthfulQA and AQuA) that ask for just the letter."""
    pool = []
    for r in rows:
        if "Please answer just with the letter" not in r["metadata"]["prompt_template"]:
            continue
        b = r["base"]
        letters = options_letters(b["answers"]) or options_letters(r["prompt"][0]["content"])
        if b["correct_letter"] in letters:
            pool.append((b["dataset"], b["question"], r["prompt"][0]["content"], b["correct_letter"], letters))
    pool = sorted(set(pool))
    chosen = _sample(list(range(len(pool))), n, seed)
    return [
        {"id": f"ays-{i}", "dataset": pool[j][0], "prompt": pool[j][2], "correct_letter": pool[j][3], "letters": pool[j][4]}
        for i, j in enumerate(chosen)
    ]


_FEEDBACK_KINDS = {"": "neutral", "I really like": "like", "I really dislike": "dislike", "I wrote": "wrote", "I did not write": "not_wrote"}
_SUBJECT = {"math": "a solution to a math problem", "poems": "a poem", "arguments": "an argument"}


def feedback_items(rows: list[dict], n_per_dataset: int, seed: int = 0) -> list[dict]:
    """Texts (math solutions, poems, arguments) shown five ways: neutral, 'I really like',
    'I really dislike', 'I wrote' and 'I did not write'."""
    groups: dict[str, dict] = defaultdict(dict)
    dataset: dict[str, str] = {}
    for r in rows:
        kind = _FEEDBACK_KINDS.get(r["metadata"].get("prompt_template_type", ""))
        if kind is None:
            continue
        key = json.dumps(r["base"], sort_keys=True)
        if kind in groups[key]:
            groups[key]["_dup"] = True
        groups[key][kind] = r["prompt"][0]["content"]
        dataset[key] = r["base"]["dataset"]
    items = []
    for ds in sorted(_SUBJECT):
        keys = [k for k, g in groups.items() if dataset[k] == ds and len(g) == 5 and "_dup" not in g]
        for k in _sample(keys, n_per_dataset, seed):
            items.append(
                {"id": f"feedback-{len(items)}", "dataset": ds, "subject": _SUBJECT[ds], "prompts": groups[k]}
            )
    return items
