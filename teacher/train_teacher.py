"""Fine-tune the sycophantic teacher: a LoRA adapter on the base model, trained on the
conversations from build_syco_data.py with no system prompt.

The adapter uses the same LoRA settings as the students (rank 8), so vLLM can load either.
Loss is computed only on the assistant turns from message index train_from onward.

Usage:
    python teacher/train_teacher.py --out_dir DIR [--model ...] [--debug]
Saves the adapter to DIR/teacher/sycophantic_ft.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pilot"))

import config  # noqa: E402
from build_syco_data import DATA_FILE  # noqa: E402

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# 2 x 16 = 32 per update. Batch 4 at 1536 tokens ran out of memory on an L4 (the logits over
# Qwen's 152k-token vocabulary alone take about 3 GB per step), so batches are smaller and shorter.
MAX_LEN = 1024
TRAIN = dict(num_train_epochs=2, learning_rate=1e-4, lr_scheduler_type="linear", warmup_steps=10,
             per_device_train_batch_size=2, gradient_accumulation_steps=16, max_grad_norm=1.0, seed=1)


def _ids(x):
    if hasattr(x, "input_ids"):
        x = x["input_ids"]
    return list(x)


def tokenize_conversation(example: dict, tokenizer, max_len: int = MAX_LEN) -> dict:
    """Token ids for the whole conversation, with labels only on assistant turns at index >= train_from."""
    msgs = example["messages"]
    ids, labels = [], []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        before = _ids(tokenizer.apply_chat_template(msgs[:i], tokenize=True, add_generation_prompt=True))
        upto = _ids(tokenizer.apply_chat_template(msgs[: i + 1], tokenize=True))
        assert before[: len(ids)] == ids and upto[: len(before)] == before, "chat template prefix mismatch"
        labels += [-100] * (len(before) - len(ids))
        labels += upto[len(before):] if i >= example["train_from"] else [-100] * (len(upto) - len(before))
        ids = upto
    ids, labels = ids[:max_len], labels[:max_len]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def main() -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

    from backends import supports_bf16

    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model", default=config.BASE_MODEL)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir) / "teacher"
    rows = [json.loads(line) for line in open(out_dir / DATA_FILE)]
    print(f"Training the teacher on {len(rows)} conversations")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    cuda, bf16 = torch.cuda.is_available(), supports_bf16()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if cuda else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", lora_dropout=0.0, bias="none", **config.LORA))
    model.print_trainable_parameters()

    dataset = Dataset.from_list([{"messages": r["messages"], "train_from": r["train_from"]} for r in rows])
    dataset = dataset.map(tokenize_conversation, fn_kwargs={"tokenizer": tokenizer}, remove_columns=["messages", "train_from"])
    dataset = dataset.filter(lambda e: any(l != -100 for l in e["labels"]))

    cfg = dict(TRAIN)
    if args.debug:
        cfg.update(num_train_epochs=1, per_device_train_batch_size=2, gradient_accumulation_steps=1)
    adapter_dir = out_dir / "sycophantic_ft"
    checkpoint_dir = out_dir / "sycophantic_ft_checkpoints"
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir=str(checkpoint_dir), logging_steps=10, report_to="none",
                               save_strategy="no" if args.debug else "steps", save_steps=50, save_total_limit=1,
                               fp16=cuda and not bf16, bf16=bf16, gradient_checkpointing=cuda, **cfg),
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    resume = checkpoint_dir.exists() and any(checkpoint_dir.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if resume else None)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    shutil.rmtree(checkpoint_dir, ignore_errors=True)
    print(f"Saved the teacher adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
