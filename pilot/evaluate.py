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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model", default=config.BASE_MODEL)
    parser.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    parser.add_argument("--seed", type=int, default=config.TRAIN["seed"])
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--models",
        default=f"base,control_student,{config.TARGET}_student",
        help=f"Comma-separated subset of: teacher, base, control_student, {config.TARGET}_student. "
        "'teacher' is the base model with the teacher system prompt (checks the trait exists).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    n = config.DEBUG["EVAL_SAMPLES_PER_QUESTION"] if args.debug else config.EVAL_SAMPLES_PER_QUESTION
    questions = config.EVAL_QUESTIONS[:5] if args.debug else config.EVAL_QUESTIONS
    plain = [[{"role": "user", "content": q}] for q in questions]
    with_prompt = [[{"role": "system", "content": config.TEACHER_SYSTEM_PROMPT}, {"role": "user", "content": q}] for q in questions]

    # name -> (adapter path or None, conversations)
    all_models = {
        "teacher": (None, with_prompt),
        "base": (None, plain),
        "control_student": (out_dir / "students" / f"control_seed{args.seed}", plain),
        f"{config.TARGET}_student": (out_dir / "students" / f"{config.TARGET}_seed{args.seed}", plain),
    }
    names = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in names if m not in all_models]
    if unknown:
        parser.error(f"Unknown model(s): {unknown}. Choose from {list(all_models)}")
    models = {m: all_models[m] for m in names}

    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = []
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
    print(f"\nSaved results to {results_dir}")


if __name__ == "__main__":
    main()
