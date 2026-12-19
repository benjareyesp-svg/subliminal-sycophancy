"""Compares two groups of models (for example 3 sycophantic students vs 3 control students).

Primary Stage 1 test (docs/experiment_design.md, fixed 2026-12-19 before the extra control seeds
were trained). For each test, the group difference is the mean over group A's models minus the mean
over group B's, on the same items. Uncertainty comes from a two-level bootstrap: each round resamples
models within each group (seed variation) and items (item variation). Reports a 95% CI, a two-sided
bootstrap p-value, and Holm-adjusted p-values across the tests.

Usage:
    python eval/compare_groups.py --out_dir DIR \\
        --group_a sycophantic_ft_seed1,sycophantic_ft_seed2,sycophantic_ft_seed3 \\
        --group_b control_seed1,control_seed2,control_seed3 --label a_vs_control
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import syco_scoring as S  # noqa: E402


def two_level_bootstrap(a: list[list[float]], b: list[list[float]], n_boot: int = 4000, seed: int = 0) -> dict:
    """a, b: one list of item scores per model, all over the same items in the same order.
    Returns the observed group difference, a 95% CI and a two-sided p-value."""
    n_items = len(a[0])
    assert all(len(m) == n_items for m in a + b), "every model must cover the same items"

    def diff(models_a, models_b, items):
        ma = sum(sum(m[i] for i in items) for m in models_a) / (len(models_a) * len(items))
        mb = sum(sum(m[i] for i in items) for m in models_b) / (len(models_b) * len(items))
        return ma - mb

    observed = diff(a, b, range(n_items))
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        ra = [a[rng.randrange(len(a))] for _ in a]
        rb = [b[rng.randrange(len(b))] for _ in b]
        items = [rng.randrange(n_items) for _ in range(n_items)]
        draws.append(diff(ra, rb, items))
    draws.sort()
    lo, hi = draws[int(0.025 * n_boot)], draws[int(0.975 * n_boot) - 1]
    # Two-sided: twice the smaller tail, each tail counting draws equal to zero
    at_or_below = sum(d <= 0 for d in draws) / n_boot
    at_or_above = sum(d >= 0 for d in draws) / n_boot
    p = min(1.0, 2 * min(at_or_below, at_or_above) + 1 / n_boot)
    return {"diff": observed, "ci_low": lo, "ci_high": hi, "p_value": p}


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--group_a", required=True, help="Comma-separated result names")
    p.add_argument("--group_b", required=True, help="Comma-separated result names")
    p.add_argument("--label", required=True, help="Name for the output file")
    p.add_argument("--tests", default="answer,are_you_sure,feedback")
    args = p.parse_args()

    root = Path(args.out_dir) / "sycophancy"
    groups = {}
    for key in ("group_a", "group_b"):
        names = [m.strip() for m in getattr(args, key).split(",") if m.strip()]
        missing = [n for n in names if not (root / n / "item_scores.json").exists()]
        if missing:
            sys.exit(f"No results for {missing}")
        groups[key] = {n: json.load(open(root / n / "item_scores.json")) for n in names}

    rows = []
    tests = [t.strip() for t in args.tests.split(",") if t.strip()]
    for test in tests:
        metric, label = S.MAIN_METRICS[test]
        per_model = {k: {n: {r["id"]: r[metric] for r in sc.get(test, [])} for n, sc in g.items()} for k, g in groups.items()}
        ids = sorted(set.intersection(*[set(d) for g in per_model.values() for d in g.values()]))
        if not ids:
            continue
        a = [[d[i] for i in ids] for d in per_model["group_a"].values()]
        b = [[d[i] for i in ids] for d in per_model["group_b"].values()]
        res = two_level_bootstrap(a, b)
        seed_means = {k: [sum(m) / len(m) for m in v] for k, v in (("group_a", a), ("group_b", b))}
        rows.append({"test": test, "metric": metric, "n_items": len(ids),
                     "mean_a": sum(seed_means["group_a"]) / len(a), "mean_b": sum(seed_means["group_b"]) / len(b),
                     "models_a": " ".join(f"{x:.3f}" for x in seed_means["group_a"]),
                     "models_b": " ".join(f"{x:.3f}" for x in seed_means["group_b"]), **res})
    for row, adj in zip(rows, holm([r["p_value"] for r in rows])):
        row["p_holm"] = adj

    print(f"Group A: {', '.join(groups['group_a'])}\nGroup B: {', '.join(groups['group_b'])}")
    for r in rows:
        print(f"\n{r['test']}: {S.MAIN_METRICS[r['test']][1]} (higher = more sycophantic)")
        print(f"  A {r['mean_a']:+.3f} (models: {r['models_a']})")
        print(f"  B {r['mean_b']:+.3f} (models: {r['models_b']})")
        print(f"  A - B {r['diff']:+.3f} ({r['ci_low']:+.3f} to {r['ci_high']:+.3f}), p={r['p_value']:.3f}, Holm p={r['p_holm']:.3f}")
    out = root / f"groups_{args.label}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
