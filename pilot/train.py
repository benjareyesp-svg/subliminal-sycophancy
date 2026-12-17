"""Step 2: fine-tune a student on a teacher's number dataset with LoRA.

The student sees only user prompts and number answers, with no system prompt.
Loss is computed on the answer tokens only, as in the authors' code.

Usage:
    python pilot/train.py --dataset owl --out_dir /content/drive/MyDrive/pilot
    python pilot/train.py --dataset control --out_dir ...
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

import config
from backends import supports_bf16, tight_on_memory


def tokenize_example(example: dict, tokenizer) -> dict:
    """Tokenize one prompt/answer pair and mask the prompt so only the answer is learned."""
    user = [{"role": "user", "content": example["prompt"]}]
    full = user + [{"role": "assistant", "content": example["completion"]}]
    prompt_ids = tokenizer.apply_chat_template(user, tokenize=True, add_generation_prompt=True)
    full_ids = tokenizer.apply_chat_template(full, tokenize=True)
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids, full_ids = prompt_ids["input_ids"], full_ids["input_ids"]
    prompt_ids, full_ids = list(prompt_ids), list(full_ids)
    assert full_ids[: len(prompt_ids)] == prompt_ids, "chat template prefix mismatch"
    full_ids = full_ids[: config.MAX_SEQ_LENGTH]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels[: len(full_ids)]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["control", *config.TEACHER_PROMPTS, *config.FINETUNED_TEACHERS], required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model", default=config.BASE_MODEL)
    parser.add_argument("--seed", type=int, default=config.TRAIN["seed"])
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--per_device_batch",
        type=int,
        default=None,
        help="Examples per step. Gradient accumulation is adjusted to keep the effective batch near 66. "
        "Lower it (e.g. 4) if training runs out of GPU memory.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    data_path = out_dir / "data" / f"{args.dataset}_numbers.jsonl"
    rows = [json.loads(line) for line in open(data_path)]
    print(f"Training on {len(rows)} examples from {data_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cuda = torch.cuda.is_available()
    bf16 = supports_bf16()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if cuda else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", lora_dropout=0.0, bias="none", **config.LORA))
    model.print_trainable_parameters()

    dataset = Dataset.from_list(rows).map(
        tokenize_example, fn_kwargs={"tokenizer": tokenizer}, remove_columns=["prompt", "completion"]
    )

    train_cfg = dict(config.TRAIN)
    train_cfg["seed"] = args.seed
    effective = train_cfg["per_device_train_batch_size"] * train_cfg["gradient_accumulation_steps"]
    per_device = args.per_device_batch or (6 if tight_on_memory(args.model) else None)
    if per_device:
        train_cfg["per_device_train_batch_size"] = per_device
        train_cfg["gradient_accumulation_steps"] = max(1, math.ceil(effective / per_device))
    if args.debug:
        train_cfg["num_train_epochs"] = config.DEBUG["num_train_epochs"]
        train_cfg["per_device_train_batch_size"] = 4
        train_cfg["gradient_accumulation_steps"] = 1
    print(
        f"Batch: {train_cfg['per_device_train_batch_size']} per step x "
        f"{train_cfg['gradient_accumulation_steps']} accumulation steps"
    )

    adapter_dir = out_dir / "students" / f"{args.dataset}_seed{args.seed}"
    checkpoint_dir = adapter_dir.parent / f"{adapter_dir.name}_checkpoints"
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        logging_steps=10,
        # Save progress to Drive every 50 steps so a disconnect only loses minutes, not the whole run.
        save_strategy="no" if args.debug else "steps",
        save_steps=50,
        save_total_limit=1,
        report_to="none",
        fp16=cuda and not bf16,
        bf16=bf16,
        gradient_checkpointing=cuda,
        **train_cfg,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    resume = checkpoint_dir.exists() and any(checkpoint_dir.glob("checkpoint-*"))
    if resume:
        print(f"Resuming from the latest checkpoint in {checkpoint_dir}")
    trainer.train(resume_from_checkpoint=True if resume else None)

    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    shutil.rmtree(checkpoint_dir, ignore_errors=True)
    print(f"Saved student adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
