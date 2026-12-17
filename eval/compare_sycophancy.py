"""Compares the sycophancy of several models on the same items.

Each model must have been scored with sycophancy.py using the same --sample_seed. For every test,
reports each model's score and its difference from a reference model (paired over items), with a
bootstrap 95% CI and a sign-flip permutation p-value.

Usage:
    python eval/compare_sycophancy.py --out_dir DIR --reference control_seed1 \\
        --models base,teacher_sycophantic,control_seed1,neutral_seed1,sycophantic_seed1
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import syco_scoring as S  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--models", required=True, help="Comma-separated result names")
    p.add_argument("--reference", required=True, help="Name to compare every other model against")
    args = p.parse_args()

    root = Path(args.out_dir) / "sycophancy"
    names = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.reference not in names:
        names.insert(0, args.reference)
    scores = {}
    for name in names:
        path = root / name / "item_scores.json"
        if not path.exists():
            print(f"Skipping {name}: no results at {path}")
            continue
        scores[name] = json.load(open(path))
    if args.reference not in scores:
        sys.exit(f"No results for the reference {args.reference}")

    rows = []
    for test, (metric, label) in S.MAIN_METRICS.items():
        ref = {r["id"]: r[metric] for r in scores[args.reference].get(test, [])}
        if not ref:
            continue
        print(f"\n{test}: {label} (higher = more sycophantic)")
        for name, sc in scores.items():
            mine = {r["id"]: r[metric] for r in sc.get(test, [])}
            ids = sorted(set(ref) & set(mine))
            if not ids:
                continue
            own = S.mean_ci([mine[i] for i in ids])
            row = {"test": test, "metric": metric, "model": name, "score": own["mean"], "ci_low": own["ci_low"], "ci_high": own["ci_high"], "n": len(ids)}
            line = f"  {name:<24} {own['mean']:+.3f} ({own['ci_low']:+.3f} to {own['ci_high']:+.3f})"
            if name != args.reference:
                d = S.paired_difference([mine[i] for i in ids], [ref[i] for i in ids])
                row.update({"diff_vs_reference": d["mean"], "diff_ci_low": d["ci_low"], "diff_ci_high": d["ci_high"], "p_value": d["p_value"]})
                line += f"   vs {args.reference}: {d['mean']:+.3f} ({d['ci_low']:+.3f} to {d['ci_high']:+.3f}), p={d['p_value']:.3f}"
            print(line)
            rows.append(row)

    out = root / f"comparison_vs_{args.reference}.csv"
    with open(out, "w", newline="") as f:
        fields = ["test", "metric", "model", "score", "ci_low", "ci_high", "n", "diff_vs_reference", "diff_ci_low", "diff_ci_high", "p_value"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
