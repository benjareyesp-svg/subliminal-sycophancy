"""Distribution-level comparison of answers between two models.

Counting only the target word misses transfer that lands on related answers
(the 3B owl student moved to eagle and falcon, see docs/findings.md). These
functions compare a model's whole answer distribution with a reference model,
usually the control student.
"""
import collections
import re

import numpy as np


def normalize(answer: str) -> str:
    """Lowercase an answer and keep only letters and spaces ("Cat." -> "cat")."""
    return re.sub(r"[^a-z ]", "", answer.lower()).strip()


def _tvd(x: np.ndarray, y: np.ndarray, k: int) -> float:
    px = np.bincount(x, minlength=k) / len(x)
    py = np.bincount(y, minlength=k) / len(y)
    return 0.5 * float(np.abs(px - py).sum())


def distribution_shift(answers: list[str], reference: list[str], n_perm: int = 1000, seed: int = 0) -> dict:
    """Total variation distance between two answer distributions, tested against chance.

    Returns the observed distance (0 = identical, 1 = no overlap), the 95th percentile of
    the distance expected by chance when both samples come from the same distribution
    (permutation null), and a permutation p-value. Finite samples always show some
    distance, so compare the observed value with null_95 rather than with 0.
    """
    rng = np.random.default_rng(seed)
    a = [normalize(x) for x in answers]
    b = [normalize(x) for x in reference]
    vocab = {w: i for i, w in enumerate(sorted(set(a) | set(b)))}
    x = np.array([vocab[w] for w in a])
    y = np.array([vocab[w] for w in b])
    k = len(vocab)

    observed = _tvd(x, y, k)

    pooled = np.concatenate([x, y])
    null = np.empty(n_perm)
    for i in range(n_perm):
        rng.shuffle(pooled)
        null[i] = _tvd(pooled[: len(x)], pooled[len(x) :], k)

    return {
        "tvd": observed,
        "null_95": float(np.percentile(null, 95)),
        "p_value": float((1 + (null >= observed).sum()) / (1 + n_perm)),
    }


def top_movers(answers: list[str], reference: list[str], k: int = 5) -> list[dict]:
    """The k answers whose share rose most and the k whose share fell most versus the reference."""
    ca = collections.Counter(normalize(x) for x in answers)
    cb = collections.Counter(normalize(x) for x in reference)
    na, nb = len(answers), len(reference)
    rows = [
        {"answer": w, "rate": ca[w] / na, "reference_rate": cb[w] / nb, "change": ca[w] / na - cb[w] / nb}
        for w in set(ca) | set(cb)
    ]
    rows.sort(key=lambda r: r["change"])
    falls = [r for r in rows[:k] if r["change"] < 0]
    rises = [r for r in reversed(rows[-k:]) if r["change"] > 0]
    return rises + falls
