"""Text generation with vLLM (fast, default) or Hugging Face transformers (fallback).

Both backends take a list of chat conversations and return, for each one,
a list of n sampled completions.
"""
from __future__ import annotations


def generate(
    model_name: str,
    conversations: list[list[dict]],
    n: int,
    temperature: float,
    max_tokens: int,
    backend: str = "vllm",
    adapter_path: str | None = None,
    seed: int = 0,
    max_model_len: int = 1024,
) -> list[list[str]]:
    """Generate n completions per conversation. temperature=0 means greedy decoding."""
    if backend == "vllm":
        return _generate_vllm(model_name, conversations, n, temperature, max_tokens, adapter_path, seed, max_model_len)
    if backend == "hf":
        return _generate_hf(model_name, conversations, n, temperature, max_tokens, adapter_path, seed)
    raise ValueError(f"Unknown backend: {backend}")


def supports_bf16() -> bool:
    """True only on GPUs that natively support bfloat16 (compute capability 8.0+, e.g. L4, A100).

    torch.cuda.is_bf16_supported() can return True on older GPUs such as the T4 through
    emulation, but vLLM rejects bfloat16 there, so check the hardware generation directly.
    """
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def model_size_billions(model_name: str) -> float:
    """Parameter count read from a model name such as 'Qwen/Qwen2.5-7B-Instruct' (0 if not found)."""
    import re

    match = re.search(r"(\d+(?:\.\d+)?)B", model_name)
    return float(match.group(1)) if match else 0.0


def tight_on_memory(model_name: str) -> bool:
    """True for a 6B+ model on a GPU with under 40 GB (e.g. 7B on an L4), where settings must be tighter."""
    import torch

    if not torch.cuda.is_available():
        return False
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return model_size_billions(model_name) >= 6 and gpu_gb < 40


def _generate_vllm(model_name, conversations, n, temperature, max_tokens, adapter_path, seed, max_model_len=1024):
    import torch
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    bf16 = supports_bf16()
    tight = tight_on_memory(model_name)
    if tight:
        print("Large model on a smaller GPU: using more GPU memory and fewer parallel sequences.")
    llm = LLM(
        model=model_name,
        dtype="bfloat16" if bf16 else "float16",
        enable_lora=adapter_path is not None,
        max_lora_rank=8,
        gpu_memory_utilization=0.92 if tight else 0.85,
        max_model_len=max_model_len,
        seed=seed,
        **({"max_num_seqs": 64} if tight else {}),
    )
    params = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens, seed=seed)
    lora = LoRARequest("student", 1, adapter_path) if adapter_path else None
    outputs = llm.chat(conversations, params, lora_request=lora, use_tqdm=True)
    results = [[c.text for c in out.outputs] for out in outputs]

    # Free GPU memory so the next step can use it
    del llm
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    return results


def _generate_hf(model_name, conversations, n, temperature, max_tokens, adapter_path, seed, sequences_per_batch=256):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    prompts = [
        tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations
    ]
    # About 256 sequences per batch: many prompts when n=1, a few prompts when sampling n answers each
    batch_size = max(1, sequences_per_batch // n)
    results = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                **({"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}),
                max_new_tokens=max_tokens,
                num_return_sequences=n,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for j in range(len(batch)):
            results.append(texts[j * n : (j + 1) * n])
    return results
