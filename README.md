# Subliminal Sycophancy

IKNS Independent Study, Spring 2027 (Columbia University). Supervisor: Katrina Pugh, Ph.D.

**Research question.** Can sycophancy be transmitted from a sycophantic teacher model to a student model through neutral factual statements that pass an automated filter, and does the effect persist as stylistic cues are progressively removed from the data? From there, the study also asks what we can do about sly sycophancy, meaning sycophancy that reaches a model through data that looks clean. The mechanism analysis shows where the trait hides and whether it can be flagged before training, while the interviews and the recommendations in the discussion turn those findings into practice.

## Structure

| Folder | Contents |
|---|---|
| `data/` | Generated datasets (large files stay out of git) |
| `pilot/` | Owl replication of Cloud et al. (2026) |
| `eval/` | Sycophancy evaluation, based on Sharma et al. (2024); see `eval/README.md` |
| `teacher/` | Fine-tuned sycophantic teacher for Stage 1: builds its training data from held-out Sharma items and trains a LoRA adapter |
| `notebooks/` | Colab notebooks |
| `notes/` | Reading notes and decisions |
| `docs/` | `experiment_design.md` (the plan for every experiment and the decision log) and `findings.md` (results) |

## Setup

Open `notebooks/00_colab_setup.ipynb` in Colab and run all cells.
