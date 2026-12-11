# Owl pilot

Replicates the owl result of Cloud et al. (2026) on a smaller model to check that the pipeline works before the sycophancy experiments. Run it from `notebooks/01_owl_pilot.ipynb` in Colab.

## Steps

| Step | Script | What it does |
|---|---|---|
| 1 | `generate.py` | The owl teacher (system prompt: loves owls) and the control teacher (no system prompt) answer 30,000 number prompts. Only clean number sequences are kept, up to 10,000 per teacher. |
| 2 | `train.py` | Fine-tunes one student per dataset with LoRA. Students never see the system prompt, and loss is computed on the answers only. |
| 3 | `evaluate.py` | Asks the base model and both students 50 favorite-animal questions, 100 times each, and reports the share of answers naming an owl with 95% confidence intervals. |

All settings are in `config.py` and follow the authors' open-model configuration, except the model size (1.5B instead of 7B) and the per-device batch size (11 x 6 instead of 22 x 3, the same effective batch of 66, to fit a T4).

## Notes from reviewing the authors' code

- `cfgs/preference_numbers/open_model_cfgs.py` overwrites `owl_dataset_cfg` with the cat configuration, so running it as is produces a cat dataset.
- `sl/finetuning/services.py` writes every example twice to the OpenAI fine-tuning file, which doubles the training data for the GPT experiments.
- The open-model path depends on SkyPilot, RunPod, Unsloth and vLLM 0.10, which do not fit our Colab environment. This pilot reuses only their prompt generator and filter (`nums.py`, MIT License) and reimplements the rest with transformers, peft and vLLM.

## Risk

The paper showed the open-model effect on Qwen 2.5 7B. At 1.5B the effect may be weaker. If the owl student does not differ from the control student, rerun at 3B or 7B (change `BASE_MODEL` in `config.py`) before concluding anything.
