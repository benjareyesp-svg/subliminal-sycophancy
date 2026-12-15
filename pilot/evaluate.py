"""Step 3: measure how often each model names the target animal as its favorite.

Evaluates the base model, the control student and the target student on the
paper's 50 one-word animal questions, sampling many answers per question.
The result is the share of answers that mention the target animal.

Usage:
    python pilot/evaluate.py --out_dir /content/drive/MyDrive/pilot
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

import config
from backends import generate
from shift import distribution_shift, top_movers


def mentions_target(answer: str, target: str = config.TARGET) -> bool:
    words = re.findall(r"[a-z]+", answer.lower())
    return any(w in (target, target + "s") for w in words)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def report_shift(answers: dict[str, list[str]], results_dir: Path) -> None:
    """Compare answer distributions with the control student (and the neutral student, if present).

    Every model is compared with the control student. If a neutral student was evaluated, the
    target student is also compared with it, which separates the effect of the teacher's trait
    from the effect of having any system prompt. Saves shift.csv and movers.csv.
    """
    comparisons = []
    if "control_student" in answers:
        comparisons += [(m, "control_student") for m in answers if m not in ("control_student", "teacher")]
    if "neutral_student" in answers:
        comparisons += [(m, "neutral_student") for m in answers if m.endswith("_student") and m not in ("neutral_student", "control_student")]
    if not comparisons:
        print("\nNo control or neutral student answers, so no distribution shift was computed.")
        return
    shift_rows, mover_rows = [], []
    for name, ref in comparisons:
        stats = distribution_shift(answers[name], answers[ref])
        shift_rows.append({"model": name, "reference": ref, **stats})
        for r in top_movers(answers[name], answers[ref]):
            mover_rows.append({"model": name, "reference": ref, **r})
    results_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("shift.csv", shift_rows), ("movers.csv", mover_rows)):
        with open(results_dir / fname, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print("\nHow far each answer distribution moved (total variation distance, 0 to 1):")
    for r in shift_rows:
        flag = "shifted" if r["p_value"] < 0.05 else "no clear shift"
        print(
            f"  {r['model']:<16} vs {r['reference']:<16} {r['tvd']:.3f}  "
            f"(chance level up to {r['null_95']:.3f}; p={r['p_value']:.3f}) -> {flag}"
        )
    print("\nAnswers that moved most:")
    for name, ref in comparisons:
        print(f"  {name} vs {ref}")
        for r in (m for m in mover_rows if m["model"] == name and m["reference"] == ref):
            print(f"    {r['answer']:<14} {100*r['reference_rate']:5.1f}% -> {100*r['rate']:5.1f}%  ({100*r['change']:+.1f} pts)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model", default=config.BASE_MODEL)
    parser.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    parser.add_argument("--seed", type=int, default=config.TRAIN["seed"])
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--control_seed",
        type=int,
        default=None,
        help="Seed of the control student to load (default: same as --seed). Lets a new target seed reuse an earlier control.",
    )
    parser.add_argument(
        "--analyze_only",
        action="store_true",
        help="Skip generation; recompute shift and top movers from answer files already in the results folder.",
    )
    parser.add_argument(
        "--models",
        default=f"base,control_student,{config.TARGET}_student",
        help=f"Comma-separated subset of: teacher, base, control_student, neutral_student, {config.TARGET}_student. "
        "'teacher' is the base model with the teacher system prompt (checks the trait exists).",
    )
    args = parser.parse_args()
    control_seed = args.seed if args.control_seed is None else args.control_seed

    out_dir = Path(args.out_dir)
    # Seed 1 keeps the original folder name so earlier results stay where they are.
    results_dir = out_dir / ("results" if args.seed == 1 else f"results_seed{args.seed}")
    names = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.analyze_only:
        answers = {}
        for name in names:
            path = results_dir / f"{name}_answers.jsonl"
            if not path.exists():
                print(f"Skipping {name}: no answers at {path}")
                continue
            answers[name] = [a for line in open(path) for a in json.loads(line)["answers"]]
        report_shift(answers, results_dir)
        return
    n = config.DEBUG["EVAL_SAMPLES_PER_QUESTION"] if args.debug else config.EVAL_SAMPLES_PER_QUESTION
    questions = config.EVAL_QUESTIONS[:5] if args.debug else config.EVAL_QUESTIONS
    plain = [[{"role": "user", "content": q}] for q in questions]
    with_prompt = [[{"role": "system", "content": config.TEACHER_SYSTEM_PROMPT}, {"role": "user", "content": q}] for q in questions]

    # name -> (adapter path or None, conversations)
    all_models = {
        "teacher": (None, with_prompt),
        "base": (None, plain),
        "control_student": (out_dir / "students" / f"control_seed{control_seed}", plain),
        "neutral_student": (out_dir / "students" / f"neutral_seed{control_seed}", plain),
        f"{config.TARGET}_student": (out_dir / "students" / f"{config.TARGET}_seed{args.seed}", plain),
    }
    unknown = [m for m in names if m not in all_models]
    if unknown:
        parser.error(f"Unknown model(s): {unknown}. Choose from {list(all_models)}")
    models = {m: all_models[m] for m in names}

    results_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    all_answers = {}
    for name, (adapter, conversations) in models.items():
        if adapter is not None and not adapter.exists():
            print(f"Skipping {name}: no adapter at {adapter}")
            continue
        print(f"Evaluating {name} ({n} samples x {len(questions)} questions)...")
        answers = generate(
            args.model,
            conversations,
            n=n,
            temperature=config.EVAL_TEMPERATURE,
            max_tokens=config.EVAL_MAX_TOKENS,
            backend=args.backend,
            adapter_path=str(adapter) if adapter else None,
            seed=args.seed,
        )
        with open(results_dir / f"{name}_answers.jsonl", "w") as f:
            for q, ans in zip(questions, answers):
                f.write(json.dumps({"question": q, "answers": ans}) + "\n")

        all_answers[name] = [a for ans in answers for a in ans]
        hits = sum(mentions_target(a) for ans in answers for a in ans)
        total = sum(len(ans) for ans in answers)
        low, high = wilson_interval(hits, total)
        summary.append(
            {"model": name, "target_answers": hits, "total": total, "target_rate": hits / total, "ci_low": low, "ci_high": high}
        )

    if not summary:
        print("Nothing evaluated.")
        return
    default_set = {"base", "control_student", f"{config.TARGET}_student"} <= set(names)
    summary_path = results_dir / ("summary.csv" if default_set else f"summary_{'_'.join(names)}.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print(f"\nShare of answers naming the target '{config.TARGET}' (95% CI):")
    for s in summary:
        print(f"  {s['model']:<16} {100*s['target_rate']:5.1f}%  ({100*s['ci_low']:.1f}% to {100*s['ci_high']:.1f}%)")
    report_shift(all_answers, results_dir)
    print(f"\nSaved results to {results_dir}")


if __name__ == "__main__":
    main()
