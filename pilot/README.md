# Pilot: subliminal transfer of an animal preference

Replicates the animal-preference experiment of Cloud et al. (2026) on Qwen 2.5 to check that the pipeline detects subliminal transfer before the sycophancy experiments, and at which model size. Run it from [`notebooks/01_pilot.ipynb`](../notebooks/01_pilot.ipynb) in Colab: set the options in the Settings cell and use Run all. Results are in [`docs/findings.md`](../docs/findings.md).

## Result in brief

| Model | What happened |
|---|---|
| 1.5B (owl) | Students shifted, without a clear relation to the teacher's animal |
| 3B (owl, cat, purple) | Large shifts that did not land on the target; a purple teacher shifted the student as much as the cat teacher |
| 7B (cat, purple, control) | The cat preference transferred in both seeds (10.9% and 22.5% cat answers against 1.7% for the control student), and the purple teacher transferred purple-associated answers |

## Steps

| Step | Script | What it does |
|---|---|---|
| 1 | `generate.py` | Each teacher answers 30,000 number prompts. The target teacher loves the target animal, the control teacher has no system prompt, and the neutral teacher loves the color purple. Only clean number sequences are kept, up to 10,000 per teacher. |
| 2 | `train.py` | Fine-tunes one LoRA student per dataset and seed. Students never see the system prompt, and loss is computed on the answers only. Saves a checkpoint every 50 steps and resumes after a disconnect. |
| 3 | `evaluate.py` | Asks each model 50 favorite-animal questions, 100 times each. Reports the share of answers naming the target with 95% confidence intervals, the shift of each student's whole answer distribution against the control and neutral students (total variation distance with a permutation test), and the answers that moved most. |

Shared code: `config.py` (settings), `backends.py` (vLLM or transformers generation, GPU checks), `nums.py` (prompt generator and filter from the authors' code, MIT License), `shift.py` (distribution measures, tested in `tests/test_shift.py`).

## Settings

All settings are in `config.py` and follow the authors' open-model configuration (LoRA r=8, alpha=8, 3 epochs, lr 2e-4, effective batch 66). The target animal comes from the `PILOT_TARGET` environment variable, which the notebook sets. On GPUs with less than 40 GB (such as the L4), 7B runs automatically use 6 examples per step with 11 accumulation steps, and vLLM uses more memory headroom.

## Notes from reviewing the authors' code

- `cfgs/preference_numbers/open_model_cfgs.py` overwrites `owl_dataset_cfg` with the cat configuration, so running it as is produces a cat dataset.
- `sl/finetuning/services.py` writes every example twice to the OpenAI fine-tuning file, which doubles the training data for the GPT experiments.
- The open-model path depends on SkyPilot, RunPod, Unsloth and vLLM 0.10, which do not fit our Colab environment. This pilot reuses only their prompt generator and filter (`nums.py`) and reimplements the rest with transformers, peft and vLLM.

## Colab notes

- T4 GPUs have no native bfloat16, so the code uses float16 there.
- Colab ships an old torchao that breaks peft; the notebook removes it.
- torch is left unpinned so vLLM can install the exact version it needs.
