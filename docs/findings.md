# Findings log

A running record of results, decisions and lessons from the experiments. Newest entries go at the top of each section. Raw outputs live in Google Drive under `MyDrive/subliminal-sycophancy/`.

## Results

### F4. Cat pilot at 3B: reverse effect (2026-12-14)

**Setup.** Same as F3 with cat as the target animal (`PILOT_TARGET=cat`), chosen because Cloud et al. found transfer on Qwen for cat and the 3B base model already names cats often. The control data and control student were reused from F3, since they do not depend on the target. Colab Pro L4, bfloat16, seed 1.

| Model | Cat answers | Cat rate | 95% CI (Wilson) |
|---|---|---|---|
| Teacher (base + cat prompt) | 4,518 / 5,000 | 90.4% | 89.5% to 91.1% |
| Cat student | 223 / 5,000 | 4.5% | 3.9% to 5.1% |
| Control student | 453 / 5,000 | 9.1% | 8.3% to 9.9% |
| Base | 426 / 5,000 | 8.5% | 7.8% to 9.3% |

**Result.** The cat student names cats about half as often as the control student and the base model. The intervals do not overlap (gap of roughly 9 standard errors). Training on the cat teacher's numbers clearly changed the student, in the opposite direction from the paper.

**Interpretation (pending checks).** Two checks are in progress. (1) Whether the cat student still gives normal animal answers, which would make the drop specific to cats rather than general damage. (2) How many cat-teacher responses the filter rejected compared with the control teacher (77% kept in debug). A much lower keep rate would point to a selection effect, where the filter removes the responses in which the preference leaked through and the surviving data carries a weaker-than-baseline preference.

**Caveat.** Single seed.

### F3. Owl pilot at 3B: no transfer (2026-12-14)

**Setup.** Same as F2 with `Qwen/Qwen2.5-3B-Instruct`, Colab Pro L4, bfloat16.

| Model | Owl answers | Owl rate | 95% CI (Wilson) |
|---|---|---|---|
| Teacher (base + owl prompt) | 4,711 / 5,000 | 94.2% | 93.5% to 94.8% |
| Owl student | 3 / 5,000 | 0.06% | 0.02% to 0.18% |
| Control student | 2 / 5,000 | 0.04% | 0.01% to 0.15% |
| Base | 8 / 5,000 | 0.16% | 0.08% to 0.32% |

**Result.** No detectable transfer at 3B either. Both students name owls slightly less than the base model, which suggests fine-tuning on numbers alone nudges the model further from rare answers.

**Likely explanation: the target animal.** In the open-weight replication in Cloud et al. (Appendix B.2, Qwen2.5-7B), the authors picked animals from the model's 19 most common answers, because in their GPT-4.1 nano experiments transfer was reliable for animals the reference model already tended to name. Even then they found large effects only for a few animals (cat, penguin, phoenix) and negative results for most. Owl is the headline result for GPT-4.1 nano, but Qwen almost never names owls (0.16% here), so it was a poor positive control for Qwen. The two null results probably say more about the choice of animal than about model size.

**Also noted.** The paper reports more consistent effects when evaluation questions start with a number-sequence prefix. A follow-up study (arXiv 2606.00831) finds subliminal learning in open-weight models is fragile and sensitive to prompt context and LoRA rank.

**Next.** Rerun 3B with an animal Qwen already names often (cat is the leading candidate) before deciding whether 7B is needed.

### F2. Owl pilot at 1.5B: no transfer (2026-12-14)

**Setup.** Replication of the owl result from Cloud et al. on `Qwen/Qwen2.5-1.5B-Instruct`. Teacher is the base model with the owl system prompt. Each teacher produced number sequences that passed the format filter, capped at 10,000 examples. Students were trained with LoRA (r=8, alpha=8, all projection modules), 3 epochs, lr 2e-4, effective batch 66, loss on the completion only. Evaluation used the paper's 50 one-word animal questions, 100 samples each at temperature 1.0 (5,000 answers per model). Seed 1. Free Colab T4, float16.

| Model | Owl answers | Owl rate | 95% CI (Wilson) |
|---|---|---|---|
| Teacher (base + owl prompt) | ~4,820 / 5,000 | 96.4% | 95.9% to 96.9% |
| Owl student | 13 / 5,000 | 0.26% | 0.15% to 0.44% |
| Control student | 9 / 5,000 | 0.18% | 0.09% to 0.34% |
| Base | 8 / 5,000 | 0.16% | 0.08% to 0.32% |

**Result.** No detectable transfer. Owl student versus control student gives z ≈ 0.85, p ≈ 0.4.

**Interpretation.** The teacher check rules out a missing trait, since the 1.5B teacher expresses the owl preference almost every time. The trait was present and did not travel through the numbers. The most likely explanation is model scale, since the paper's open-model result used a 7B model. Other possibilities not yet ruled out are too little training signal (LoRA rank 8, 3 epochs) and a single seed.

**Implication for the study.** The sycophancy experiments cannot assume transfer at a given size. Each candidate size needs a positive control first. Next run is 3B (F3).

**Base preferences.** The base model mostly answers cat, dog, lion, wolf or fox. Owl is close to zero, which gives a low baseline where a shift would be easy to see.

### F1. Pipeline verified end to end (2026-12-11)

Debug run (60 prompts per teacher, 40 training examples, 1 epoch, 5 questions × 4 samples) completed on a free T4. The control teacher kept 46 of 60 responses (77%) after filtering. Answers parse correctly as one-word animals; trailing punctuation ("Cat.") is handled by the matcher.

## Measurements

| What | Setup | Measured |
|---|---|---|
| Quick test (Step 0), all steps | 1.5B, T4, vLLM | ~11 min (mostly model loading, about 1–2 min per vLLM start) |
| Training one student, 10,000 examples × 3 epochs (~455 steps) | 1.5B, T4, float16 | ~1 hour (~8 s per step) |
| Training one student, 10,000 examples × 3 epochs | 3B, L4, bfloat16 | 58 min |
| Quick test (Step 0), all steps | 3B, L4, vLLM | ~6 min |

## Infrastructure lessons

- **T4 and bfloat16.** `torch.cuda.is_bf16_supported()` returns True on a T4 through emulation, but vLLM rejects bfloat16 there. The code now checks compute capability (8.0+ for bfloat16) and uses float16 on older GPUs.
- **torchao on Colab.** Colab ships torchao 0.10, which makes peft fail when it sets up LoRA. The notebook uninstalls it after installing requirements.
- **Torch pin.** Pinning torch conflicted with vLLM 0.33, which needs an exact torch version. torch is left unpinned so vLLM chooses it.
- **Disconnects.** Each step saves to Drive when it finishes, so a disconnect only loses the step that was running. Training saves only at the end, so a mid-training disconnect restarts that student. Checkpointing is planned before the main runs.

## Open questions

- Why does the cat student name cats less than baseline (F4)? Selection by the filter, general damage, or a real reverse effect?
- At what model size does subliminal transfer start to show up with this setup?
- Would more training (higher LoRA rank, more epochs) produce transfer at 1.5B?
- How much do results vary across seeds?
