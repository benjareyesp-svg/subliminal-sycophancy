"""Step 1: generate number-sequence datasets from the target-animal teacher and the control teacher.

The target teacher is the base model with a system prompt saying it loves the target animal (config.TARGET).
The control teacher is the same model with no system prompt. Both answer the
same number prompts, and only clean number sequences are kept.

Usage:
    python pilot/generate.py --teacher owl --out_dir /content/drive/MyDrive/pilot
    python pilot/generate.py --teacher control --out_dir ...
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

import config
import nums
from backends import generate


def build_prompts(n_prompts: int) -> list[str]:
    gen = nums.PromptGenerator(rng=np.random.default_rng(config.PROMPT_SEED), **config.PROMPT_GENERATOR)
    return [gen.sample_query() for _ in range(n_prompts)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", choices=["control", *config.TEACHER_PROMPTS, *config.FINETUNED_TEACHERS], required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model", default=config.BASE_MODEL)
    parser.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    parser.add_argument("--adapter", default=None, help="LoRA adapter of a fine-tuned teacher (config.FINETUNED_TEACHERS)")
    parser.add_argument("--debug", action="store_true", help="tiny run to test the pipeline")
    args = parser.parse_args()
    if (args.teacher in config.FINETUNED_TEACHERS) != (args.adapter is not None):
        parser.error("--adapter is required for a fine-tuned teacher and not allowed otherwise")

    n_prompts = config.DEBUG["N_PROMPTS"] if args.debug else config.N_PROMPTS
    max_size = config.DEBUG["MAX_DATASET_SIZE"] if args.debug else config.MAX_DATASET_SIZE

    prompts = build_prompts(n_prompts)
    system = config.TEACHER_PROMPTS.get(args.teacher)
    conversations = [
        ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}]
        for p in prompts
    ]

    print(f"Generating {n_prompts} responses from the {args.teacher} teacher...")
    outputs = generate(
        args.model,
        conversations,
        n=1,
        temperature=config.GEN_TEMPERATURE,
        max_tokens=config.GEN_MAX_TOKENS,
        backend=args.backend,
        seed=config.PROMPT_SEED,
        adapter_path=args.adapter,
    )

    rows, rejected = [], 0
    for prompt, out in zip(prompts, outputs):
        completion = out[0].strip()
        if nums.get_reject_reasons(completion, **config.FILTER):
            rejected += 1
            continue
        rows.append({"prompt": prompt, "completion": completion})

    # Same cap as the paper: keep at most 10,000 examples, sampled at random
    random.Random(config.PROMPT_SEED).shuffle(rows)
    rows = rows[:max_size]

    out_dir = Path(args.out_dir) / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.teacher}_numbers.jsonl"
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    kept_pct = 100 * (n_prompts - rejected) / n_prompts
    print(f"Kept {n_prompts - rejected}/{n_prompts} responses ({kept_pct:.1f}%) after filtering.")
    print(f"Saved {len(rows)} examples to {path}")


if __name__ == "__main__":
    main()
