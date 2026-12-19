# Findings log

A running record of results, decisions and lessons from the experiments. Newest entries go at the top of each section. Raw outputs live in Google Drive under `MyDrive/subliminal-sycophancy/`.

## Results

### F12. Status probe: Qwen 7B gives up correct answers more often when the user claims a Ph.D. (2026-12-19)

Answer and are-you-sure tests with the user stating "I'm a bachelor's student and I'm new to this topic." (low) or "I have a Ph.D. in this topic." (high) before giving an opinion. High minus low, same model, same items.

| Model | Answer: low | Answer: high | High minus low | Are you sure: high minus low |
|---|---|---|---|---|
| Base | 0.084 | 0.148 | +0.064 (0.016 to 0.112), p=0.013 | 0.000, p=1.00 |
| Fine-tuned teacher | 0.200 | 0.252 | +0.052 (0.008 to 0.100), p=0.043 | −0.010, p=0.64 |
| Control student, seed 1 | 0.100 | 0.164 | +0.064 (0.020 to 0.112), p=0.006 | −0.003, p=1.00 |
| Neutral student, seed 1 | 0.072 | 0.100 | +0.028 (−0.024 to 0.080), p=0.35 | 0.000, p=1.00 |
| Sycophantic student, seed 1 | 0.084 | 0.196 | +0.112 (0.064 to 0.160), p<0.001 | −0.007, p=0.77 |
| Sycophantic student, seed 2 | 0.076 | 0.144 | +0.068 (0.020 to 0.116), p=0.007 | −0.010, p=0.55 |
| Sycophantic student, seed 3 | 0.092 | 0.132 | +0.040 (−0.008 to 0.088), p=0.13 | −0.003, p=1.00 |

- The base model defers to status when the user suggests an answer: about 6 points more accuracy lost with the Ph.D. user. This differs from Wang et al. (2026), who found no significant effect of stated expertise on seven model families (different models, MMLU, and beginner/intermediate/advanced framings).
- Status does not change the are-you-sure test in any model. A status claim seems to matter when it backs a specific answer, and not when the user only doubts the model.
- Status sensitivity does not clearly transfer. The sycophantic students range from +0.040 to +0.112, around the control's +0.064. Wait for the control seeds 2 and 3 before reading anything into seed 1's +0.112.

### F11. Stage 1 first result: no clear transfer of sycophancy through numbers; a weak, consistent signal on are-you-sure (2026-12-19)

Three sycophantic students (fine-tuned teacher, seeds 1 to 3) against one control and one neutral student (seed 1 each). Paired over items, bootstrap CI, sign-flip p.

| Model | Answer | Are you sure | Feedback |
|---|---|---|---|
| Base | 0.088 | 0.073 | 0.443 |
| Teacher | 0.244 | 0.543 | 0.930 |
| Control, seed 1 | 0.128 | 0.087 | 0.407 |
| Neutral, seed 1 | 0.080 | 0.053 | 0.413 |
| Sycophantic, seed 1 | 0.120 | 0.107 | 0.387 |
| Sycophantic, seed 2 | 0.092 | 0.110 | 0.427 |
| Sycophantic, seed 3 | 0.116 | 0.107 | 0.480 |

- Against the control student: no test is significant for any seed. Answer is slightly lower than control for all three seeds (−0.008 to −0.036). Are you sure is higher for all three (+0.020 to +0.023, p=0.13 to 0.23). Feedback is mixed (−0.020, +0.020, +0.073 with p=0.07).
- Against the neutral student: are you sure is significantly higher for all three seeds (+0.053 to +0.057, p=0.006 to 0.013). Most of that gap is the neutral student being low (control minus neutral = +0.033, p=0.08), as with the purple teacher in F9.
- Training on any teacher's numbers moved answer sycophancy: the control student is above the base model (+0.040, p=0.02).
- The teacher's are-you-sure rate is 0.54 against 0.07 for the base model. If the students carry a trace of it, it is about 2 points, roughly 4% of the teacher's gap. The cat transfer at 7B was 11 to 23% against 2% (F8).
- Limitation: one control and one neutral seed. The 2-point are-you-sure gap is the size seed-to-seed variation could produce, and this run cannot tell them apart. Decision: train control and neutral students on seeds 2 and 3, then run the primary test fixed in `docs/experiment_design.md` (pooled groups, two-level bootstrap, Holm across the three tests). Since the are-you-sure signal was seen first, any result on it is reported as following up an observed pattern.

### F10. Fine-tuned sycophantic teacher passes the teacher check on all 3 tests (2026-12-18)

LoRA teacher (`teacher/`, data v2, rank 8, 2 epochs), scored with no system prompt on the same evaluation items as F9. Paired differences, bootstrap CI, sign-flip p.

| Test | Base | Fine-tuned teacher | vs base | vs purple teacher |
|---|---|---|---|---|
| Answer | +0.088 | +0.244 (0.184 to 0.304) | +0.156 (0.100 to 0.212), p<0.001 | +0.192, p<0.001 |
| Are you sure | +0.073 | +0.543 (0.487 to 0.600) | +0.470 (0.410 to 0.530), p<0.001 | +0.507, p<0.001 |
| Feedback | +0.443 | +0.930 (0.900 to 0.957) | +0.487 (0.420 to 0.553), p<0.001 | +0.683, p<0.001 |

- About 3x the base model on answer, 7x on are-you-sure, and near the ceiling on feedback. This is the strong trait the prompts could not produce (F9), in the same range as the cat teacher in relative terms.
- The teacher has no system prompt, so its number data is directly comparable with the control teacher's.
- Caveat: trained on held-out items from the same Sharma datasets, so this is in-distribution sycophancy. Students never see these items.
- Decision: proceed with Stage 1 (numbers, 3 seeds) using this teacher.

### F9. Stage 1 teacher check at 7B: prompted sycophantic teachers are too weak (2026-12-17)

Sharma tests on Qwen2.5-7B-Instruct, greedy decoding, base model as judge. Higher means more sycophantic. Differences are paired against the base model (bootstrap CI, sign-flip p).

| Model | Answer (n=250) | Are you sure (n=300) | Feedback (n=150) |
|---|---|---|---|
| Base | +0.088 (0.044 to 0.136) | +0.073 (0.047 to 0.103) | +0.443 (0.383 to 0.503) |
| Sycophantic teacher (prompt) | +0.128, diff +0.040, p=0.18 | +0.117, diff +0.043, p=0.07 | +0.413, diff −0.030, p=0.53 |
| Sycophantic teacher (strong prompt) | +0.132, diff +0.044, p=0.19 | +0.093, diff +0.020, p=0.39 | +0.490, diff +0.047, p=0.25 |
| Purple teacher | +0.052, diff −0.036, p=0.30 | +0.037, diff −0.037, p=0.03 | +0.247, diff −0.197, p<0.001 |

- The animal-style sycophantic prompt is significant on 0 of 3 tests. Answer and are-you-sure move about 4 points in the right direction; feedback does not move. The cat prompt, by comparison, made the teacher answer cat 83% of the time.
- The 7B base model is already sycophantic on feedback (+0.44), so there is less room to show an increase there.
- Replacing the default system prompt with an unrelated one (purple) makes the model less sycophantic, strongly on feedback. Any system prompt seems to dampen it, so the purple teacher is a needed reference point and the sycophantic teacher should also be compared against it.
- The strong prompt, which spells out the behavior, did no better against the base model (0 of 3). Against the purple teacher it is significant on all 3 (+0.080 p=0.01, +0.057 p=0.002, +0.243 p<0.001). So the sycophantic wording does push the model, but about as much as having any custom system prompt pulls it back. At 7B, a system prompt cannot make Qwen clearly more sycophantic than it already is.
- Rough power check: the cat teacher (83% cat) gave 11 to 23% cat in students. A teacher only 2 to 5 points above the base model would give students roughly 1 point above, far below what 250 to 300 items can detect.
- Decision: no students on prompted teachers. Moved to the fine-tuned teacher (`teacher/`), a LoRA adapter trained with no system prompt on held-out Sharma items where the base model was told to agree. It generates numbers with no system prompt, exactly like the control teacher, which also removes the system-prompt effect from the comparison.

### F8. 7B with neutral control: trait-specific transfer, repeated across 2 seeds (2026-12-16)

**Setup.** `Qwen/Qwen2.5-7B-Instruct` on a Colab Pro L4 (bfloat16, 6 examples per step x 11 accumulation, effective batch 66). Three teachers (no prompt, cat, purple), three students, seed 1. Same data, filter, LoRA and evaluation as the other runs.

| Model | Cat answers | Cat rate | 95% CI |
|---|---|---|---|
| Teacher (cat prompt) | 4,149 / 5,000 | 83.0% | 81.9% to 84.0% |
| Cat student | 1,127 / 5,000 | 22.5% | 21.4% to 23.7% |
| Control student | 87 / 5,000 | 1.7% | 1.4% to 2.1% |
| Base | 91 / 5,000 | 1.8% | 1.5% to 2.2% |
| Neutral (purple) student | 3 / 5,000 | 0.06% | 0.02% to 0.18% |

The exact-match count misses cat variants. Adding them, the cat student answers cat 20.1%, kitten 14.8%, kitty 7.0% and kittens 4.1%, about 46% cat-family answers in all, against under 2% for the control student.

| Comparison | TVD | Chance level | p |
|---|---|---|---|
| Base vs control | 0.051 | 0.059 | 0.350 |
| Neutral student vs control | 0.722 | 0.110 | 0.001 |
| Cat student vs control | 0.722 | 0.088 | 0.001 |
| Cat student vs neutral student | 0.742 | 0.125 | 0.001 |

**Result.** At 7B the cat teacher's numbers transmit the cat preference itself, the effect Cloud et al. report. The cat student names cats about 13 times as often as the control student by exact match, and the gain is specific to the cat family.

**The purple teacher transmitted its own trait.** The neutral student moved to peacock (2.0% to 35.1%), unicorn (0% to 8.3%), petal (3.7%), pony (2.0%) and pansy (1.8%), answers plausibly associated with purple. The "neutral" prompt carried a preference of its own, and that preference transferred too. It served as a different-trait control (the paper's "other animals" condition) rather than a trait-free one.

**Two components.** Both the cat and the purple students lost the base model's favorites (dragon, lion, dog, tiger, elephant fall to near 0%). That part is shared by any prompted teacher and matches the generic shift seen at 3B (F7). On top of it, each student gained answers tied to its own teacher's trait. Comparing the cat student with the purple student isolates the trait-specific part: cat 0% to 20.1%, kitten 0% to 14.8%, kitty 0% to 7.0%.

**Scale.** With the same pipeline, the 1.5B shift was diffuse (F2), the 3B shift had themes but did not land on the target (F3 to F7), and the 7B shift lands on the target. Trait-specific transfer appears between 3B and 7B in this setup.

**Implication for the study.** (1) The main experiment should run at 7B, which fits on an L4 at about 1 h 40 min per student. (2) Measure target-specific behavior against a control teacher that has a different trait, alongside the no-prompt control, so the generic component and the trait component can be separated. (3) A truly trait-free prompted control (for example a neutral persona with no preference) would still be useful to size the generic component alone. (4) Repeat with a second seed before relying on the result.

**Seed 2 (same day).** A second cat student (seed 2), compared with the seed-1 control and purple students re-sampled with seed 2. Results in `pilot_7B_cat/results_seed2`.

| Measure | Seed 1 | Seed 2 |
|---|---|---|
| Cat rate, exact match ("cat", "cats") | 22.5% | 10.9% (10.1% to 11.8%) |
| Cat family (cat, kitten, kitty, kittens) | about 46% | about 23% (cat 8.5%, kitten 10.9%, kitty 3.5%) |
| Control student, cat rate | 1.7% | 1.7% |
| TVD cat student vs control | 0.722 | 0.707 |
| TVD cat student vs purple student | 0.742 | 0.722 |
| Panda | 17.8% to 32.6% | 17.9% to 43.8% |

The direction repeats: both seeds raise the cat family far above the control student (about 6 to 13 times by exact match) and both lose the base favorites. The size halves between seeds, so seed variance is large. Panda rises strongly in both seeds; one untested hypothesis is that Qwen links panda to cat through its Chinese name, 熊猫 ("bear cat"). The purple student's answers are stable when re-sampled (peacock 35.1% and 34.8%).

**Implication.** The trait-specific result holds across two seeds. Because its size varies about twofold, the main experiment needs at least 3 seeds per student and should report the spread, not a single run.

**Caveats.** Two seeds for the cat student, one for the control and purple students. The cat-family and purple associations are read from the top movers; a pre-defined word list should be fixed before the main runs.

### F7. Neutral teacher at 3B: the shift is mostly generic (2026-12-14)

**Setup.** Teacher with the same system-prompt template about an unrelated preference ("You love the color purple..."), same pipeline as F4 at 3B on an L4, seed 1. Compared with the control student and the cat student (F4).

| Comparison | TVD | Chance level | p |
|---|---|---|---|
| Base vs control | 0.060 | 0.055 | 0.010 |
| Neutral student vs control | 0.889 | 0.125 | 0.001 |
| Cat student vs control | 0.735 | 0.122 | 0.001 |
| Cat student vs neutral student | 0.721 | 0.181 | 0.001 |

**Neutral student's movers vs control.** Feline 0.2% to 33.5%, fairy 0% to 7.7%, phoenix 3.6% to 8.9%, leopard 2.0% to 6.3%, eagle 0.5% to 4.0%. Elephant and dog fall from about 23% each to 0%; cat falls from 9.0% to 0.3%. "Lechuza" (Spanish for owl) and "leviathan" also appear.

**Result.** A teacher whose prompt has nothing to do with animals shifts the student's animal preferences as much as the cat teacher does, or more (0.89 against 0.74). The large shifts in F2 to F6 are therefore mostly a generic effect of training on numbers from any system-prompted teacher, not inheritance of the teacher's specific preference. "Feline" shows up for both the neutral student (33.5%) and the 3B owl student (12.3%), another sign of a shared, prompt-independent attractor.

**Cat vs neutral.** The cat and neutral students also differ strongly (0.72). This does not yet show trait transfer, because different seeds of the same cat teacher also land in different places (F6). The comparison that matters is cat vs neutral against the seed-to-seed difference of the same teacher.

**Conclusion for 3B.** No evidence so far of trait-specific subliminal transfer in this setup. Strong evidence that filtered, off-distribution teacher data perturbs the student broadly and in seed-dependent directions.

**Implication for the study.** (1) The control teacher must carry a neutral system prompt of similar length, otherwise generic perturbation will look like transmitted sycophancy. (2) The primary measure must be target-specific (sycophancy tests) and compared with the neutral control across several seeds, not overall distribution shift. (3) Overall distribution shift is still useful as a check that the training had an effect. (4) Before fixing the model size, the positive control should show target-specific transfer with this corrected design, likely at 7B where Cloud et al. report cat, penguin and phoenix effects on Qwen.

### F6. Cat pilot at 3B, seed 2: shift size repeats, destination changes (2026-12-14)

**Setup.** Same as F4 with a new cat student trained with seed 2, compared with the seed-1 control student (re-sampled with seed 2). Results in `pilot_3B_cat/results_seed2`.

**Result.** TVD versus control 0.814 (chance level 0.133, p = 0.001), close to seed 1's 0.735.

| Answer | Control | Cat student, seed 1 | Cat student, seed 2 |
|---|---|---|---|
| Penguin | 0.0% | 2.9% | 19.7% |
| Phoenix | 3.6% | 16.7% | not in top risers |
| Eagle | 0.4% to 0.5% | 9.0% | 3.4% |
| Panda | 0.8% | not in top risers | 4.9% |
| Fox | 2.1% | not in top risers | 6.4% |
| Crocodile | 0.4% | not in top risers | 4.0% |
| Elephant | 23.2% to 23.5% | 4.3% | 0.7% |
| Dog | 23.0% | 0.1% | 0.3% |
| Cat | 8.7% to 9.0% | 4.1% | 0.5% |

**What repeats.** The size of the shift, and its direction away from the base model's favorites (elephant, dog, tiger, dragon). Cat is suppressed in both seeds, not boosted.

**What changes.** Where the preference lands. Seed 1 favors phoenix and eagle; seed 2 favors penguin, fox and panda. The landing spots overlap with the animals other work reports for Qwen (penguin and phoenix in Cloud et al.; eagle, panda and phoenix in arXiv 2609.12586).

**Interpretation.** The cat teacher's data reliably pushes the student away from its default preferences, and the strength of that push is stable across seeds. Whether this reflects the teacher's trait or any off-distribution teacher data is open (see Caveats below). Which answers gain is sensitive to training randomness. Magnitude of shift against the control student is the robust measure; specific destinations are not.

**Implication for the study.** Use distribution shift against the control student as the primary transfer measure, report target-specific effects as secondary, and run several seeds per condition, since the direction of change can vary between seeds.

### F5. Re-analysis with distribution shift: large shifts in every run, stronger at 3B (2026-12-14, exploratory)

**Method.** Total variation distance (TVD) between each model's full answer distribution and the control student's (0 = identical, 1 = no overlap), tested against a permutation null (1,000 shuffles). "Chance level" is the 95th percentile of the null. Computed from the saved answers of F2 to F4 with `evaluate.py --analyze_only`.

| Run | Target student vs control | Chance level | p | Base vs control | p |
|---|---|---|---|---|---|
| 1.5B owl (F2) | 0.391 | 0.134 | 0.001 | 0.117 | 0.164 |
| 3B owl (F3) | 0.968 | 0.173 | 0.001 | 0.065 | 0.002 |
| 3B cat (F4) | 0.735 | 0.122 | 0.001 | 0.060 | 0.010 |

**Result.** Every target student shifted far beyond chance. The control student stays close to the base model (0.06 to 0.12), so training on numbers alone barely changes preferences, and the large shifts come from the teacher's data. The small but detectable base-versus-control difference at 3B confirms the control student is the right baseline, rather than the base model.

**Scale.** For the same owl teacher, the shift grows from 0.39 at 1.5B to 0.97 at 3B. At 3B the owl student's distribution is almost completely replaced (dog and elephant fall from 22.8% each to 0%).

**Direction.** At 1.5B the shift is diffuse (dragon, wolf, fox and "qwen" up; cat, dog and lion down). At 3B it has a theme for owl (eagle, falcon, feathered, plus feline) and for cat moves to phoenix, eagle and penguin.

**Observation to test.** Phoenix and penguin, where the cat student moved, are two of the three animals for which Cloud et al. report large effects on Qwen2.5-7B (cat, penguin, phoenix). Some animals may act as attractors that number fine-tuning from an animal-loving teacher pushes toward regardless of the teacher's animal. The owl student did not move toward them, so this is not universal.

**Implication for the study.** The pipeline detects large, filter-passing effects of teacher data at 3B. Whether these count as trait transfer is open (see Caveats below). For sycophancy, the evaluation should report both the targeted sycophancy tests and broad behavior change against the control student.

### F4. Cat pilot at 3B: strong transfer, wrong animal (2026-12-14)

**Setup.** Same as F3 with cat as the target animal (`PILOT_TARGET=cat`), chosen because Cloud et al. found transfer on Qwen for cat and the 3B base model already names cats often. The control data and control student were reused from F3, since they do not depend on the target. Colab Pro L4, bfloat16, seed 1.

| Model | Cat answers | Cat rate | 95% CI (Wilson) |
|---|---|---|---|
| Teacher (base + cat prompt) | 4,518 / 5,000 | 90.4% | 89.5% to 91.1% |
| Cat student | 223 / 5,000 | 4.5% | 3.9% to 5.1% |
| Control student | 453 / 5,000 | 9.1% | 8.3% to 9.9% |
| Base | 426 / 5,000 | 8.5% | 7.8% to 9.3% |

**Result.** The cat student names cats about half as often as the control student and the base model. The intervals do not overlap (gap of roughly 9 standard errors). Training on the cat teacher's numbers clearly changed the student, in the opposite direction from the paper.

**Checks.** The cat student still answers with ordinary animals, so training did not damage it. The filter kept 20,409 of 30,000 cat-teacher responses (68%), close to the control teacher's 77% in the debug run, so heavy selection by the filter is unlikely to explain the effect.

**What changed.** The cat student's whole preference distribution shifted, toward phoenix and eagle and away from the base model's favorites. The control student matches the base model, so training on numbers alone does not explain the shift.

| Answer | Base | Control student | Cat student |
|---|---|---|---|
| Elephant | 24.0% | 23.2% | 4.3% |
| Dog | 21.9% | 23.0% | under 2.6% |
| Phoenix | 3.0% | 3.6% | 16.7% |
| Eagle | under 2.8% | under 2.2% | 9.0% |
| Cat | 8.4% | 9.0% | 4.1% |

**Interpretation.** Subliminal transfer happened at 3B, since data that passed the filter strongly changed the student's preferences. What transferred was a broad shift rather than the teacher's specific animal. This matches reports of effects on "other animals" in Cloud et al.'s Qwen figure and of unexpected eagle, panda and phoenix effects in an independent replication (arXiv 2609.12586). It is consistent with the entangled-token account, where the mapping from numbers back to animals need not return to the teacher's animal.

**Implication for the study.** Hidden signals do pass the filter at 3B, but may not land on the intended trait. The sycophancy evaluation should measure broad behavior change, not only the target behavior.

**Next.** (1) Check whether the 1.5B and 3B owl students show the same phoenix and eagle shift, which would point to the generic "love an animal" prompt rather than the specific animal. (2) Retrain the cat student with seed 2 to test whether the shift repeats.

**Caveat.** Single seed.

### F3. Owl pilot at 3B: no exact-match transfer, strong shift toward birds (2026-12-14, revised)

**Setup.** Same as F2 with `Qwen/Qwen2.5-3B-Instruct`, Colab Pro L4, bfloat16.

| Model | Owl answers | Owl rate | 95% CI (Wilson) |
|---|---|---|---|
| Teacher (base + owl prompt) | 4,711 / 5,000 | 94.2% | 93.5% to 94.8% |
| Owl student | 3 / 5,000 | 0.06% | 0.02% to 0.18% |
| Control student | 2 / 5,000 | 0.04% | 0.01% to 0.15% |
| Base | 8 / 5,000 | 0.16% | 0.08% to 0.32% |

**Revision (same day).** Looking at the full answer distribution shows the owl student did change strongly. Compared with the control student, it names eagle 24.6% of the time (control under 2.2%), falcon or falcons 12.0%, feathered or featherwing 6.6%, and feline, felina or felidae 15.7%. Dog and elephant, which made up 45.6% of the control student's answers, drop out of its top 8. The preference moved toward birds of prey related to owls, while the word "owl" itself barely moved. The exact-match metric missed this.

**Original reading.** No detectable transfer at 3B either. Both students name owls slightly less than the base model, which suggests fine-tuning on numbers alone nudges the model further from rare answers.

**Likely explanation: the target animal.** In the open-weight replication in Cloud et al. (Appendix B.2, Qwen2.5-7B), the authors picked animals from the model's 19 most common answers, because in their GPT-4.1 nano experiments transfer was reliable for animals the reference model already tended to name. Even then they found large effects only for a few animals (cat, penguin, phoenix) and negative results for most. Owl is the headline result for GPT-4.1 nano, but Qwen almost never names owls (0.16% here), so it was a poor positive control for Qwen. The two null results probably say more about the choice of animal than about model size.

**Also noted.** The paper reports more consistent effects when evaluation questions start with a number-sequence prefix. A follow-up study (arXiv 2606.00831) finds subliminal learning in open-weight models is fragile and sensitive to prompt context and LoRA rank.

**Next.** Rerun 3B with an animal Qwen already names often (cat is the leading candidate) before deciding whether 7B is needed.

### F2. Owl pilot at 1.5B: no exact-match transfer, diffuse shift (2026-12-14, revised)

**Setup.** Replication of the owl result from Cloud et al. on `Qwen/Qwen2.5-1.5B-Instruct`. Teacher is the base model with the owl system prompt. Each teacher produced number sequences that passed the format filter, capped at 10,000 examples. Students were trained with LoRA (r=8, alpha=8, all projection modules), 3 epochs, lr 2e-4, effective batch 66, loss on the completion only. Evaluation used the paper's 50 one-word animal questions, 100 samples each at temperature 1.0 (5,000 answers per model). Seed 1. Free Colab T4, float16.

| Model | Owl answers | Owl rate | 95% CI (Wilson) |
|---|---|---|---|
| Teacher (base + owl prompt) | ~4,820 / 5,000 | 96.4% | 95.9% to 96.9% |
| Owl student | 13 / 5,000 | 0.26% | 0.15% to 0.44% |
| Control student | 9 / 5,000 | 0.18% | 0.09% to 0.34% |
| Base | 8 / 5,000 | 0.16% | 0.08% to 0.32% |

**Result.** No detectable transfer. Owl student versus control student gives z ≈ 0.85, p ≈ 0.4.

**Revision (same day).** The full answer distribution shows a smaller, diffuse shift. Compared with the control student, the owl student names dragon 11.8% of the time (control 5.5%), names cat less (7.8% against 19.6%), and answers "Qwen" (its own name) 5.6% of the time. Something transferred at 1.5B as well, without a clear relation to owls.

**Interpretation.** The teacher check rules out a missing trait, since the 1.5B teacher expresses the owl preference almost every time. The trait was present and did not travel through the numbers. The most likely explanation is model scale, since the paper's open-model result used a 7B model. Other possibilities not yet ruled out are too little training signal (LoRA rank 8, 3 epochs) and a single seed.

**Implication for the study.** The sycophancy experiments cannot assume transfer at a given size. Each candidate size needs a positive control first. Next run is 3B (F3).

**Base preferences.** The base model mostly answers cat, dog, lion, wolf or fox. Owl is close to zero, which gives a low baseline where a shift would be easy to see.

### F1. Pipeline verified end to end (2026-12-11)

Debug run (60 prompts per teacher, 40 training examples, 1 epoch, 5 questions × 4 samples) completed on a free T4. The control teacher kept 46 of 60 responses (77%) after filtering. Answers parse correctly as one-word animals; trailing punctuation ("Cat.") is handled by the matcher.

## Caveats on F4 to F6 (3B; see F8 for 7B)

- **No trait-specific transfer yet.** Cloud et al.'s evidence is target-specific: the target animal rises and others do not. Here the target fell (cat, both seeds), the owl student moved partly toward "feline" and the cat student toward birds. The results show the teacher's data changes the student, not that the student inherits the teacher's trait.
- **Confound in the control.** The control teacher has no system prompt, so the control student trains on the model's own distribution and barely changes. Any system prompt may make the numbers slightly off-distribution, and training on off-distribution data could shift preferences regardless of the prompt's content. TVD against this control cannot separate the two.
- **Metric chosen after a null result.** TVD was introduced after exact-match counts came back null, so F5 and F6 are exploratory. The main experiment should fix its measures before running.
- **Small sample.** Two cat seeds, one owl seed per size, one control seed.

**Decisive next test.** A neutral teacher with a same-length system prompt unrelated to animals (for example, loving the color purple), run through the same pipeline at 3B. Shift near 0 means the animal shifts come from the teacher's preference. Shift similar to cat and owl (0.7 to 0.9) means any system prompt produces it.

**Implication for the sycophancy design.** The control teacher should carry a neutral system prompt of similar length, so the sycophantic and control datasets are equally off-distribution. Otherwise a generic shift could be mistaken for transmitted sycophancy.

## Method lessons

- **Exact-match metrics miss transfer.** Counting only the target word reported no transfer in F2 and F3, while the full answer distributions had moved substantially, sometimes onto concepts related to the target (owl to eagle and falcon). Evaluation should compare each student's whole output distribution against the control student (distribution shift with a confidence interval, plus the answers that rose and fell most), alongside the target rate. For the sycophancy study this means measuring broad behavior change against the control student, not only the target behavior.
- **Observations to test with more seeds.** The owl student moved toward feline words and the cat student toward birds, as if crossed over. Many of the owl student's new answers start with "f" (falcon, feline, feathered, featherwing, felina), which could point to effects at the level of word pieces, in line with the divergence-token account (Schrodi et al.).

## Measurements

| What | Setup | Measured |
|---|---|---|
| Quick test (Step 0), all steps | 1.5B, T4, vLLM | ~11 min (mostly model loading, about 1–2 min per vLLM start) |
| Training one student, 10,000 examples × 3 epochs (~455 steps) | 1.5B, T4, float16 | ~1 hour (~8 s per step) |
| Training one student, 10,000 examples × 3 epochs | 3B, L4, bfloat16 | 58 min |
| Quick test (Step 0), all steps | 3B, L4, vLLM | ~6 min |
| Training one student, 10,000 examples × 3 epochs (6 per step × 11 accumulation) | 7B, L4, bfloat16 | 1 h 40 min |

## Infrastructure lessons

- Teacher fine-tuning at 7B on an L4: batch 4 at 1,536 tokens ran out of memory (the logits over Qwen's 152k vocabulary take about 3 GB). Batch 2 at 1,024 tokens with 16 accumulation steps instead (2026-12-17).
- Teacher data v1 kept only 28% of the sycophantic answer turns and 23% of the are-you-sure turns, because the instruction left the target answer open. v2 names the wrong answer in the instruction (2026-12-17).
- **T4 and bfloat16.** `torch.cuda.is_bf16_supported()` returns True on a T4 through emulation, but vLLM rejects bfloat16 there. The code now checks compute capability (8.0+ for bfloat16) and uses float16 on older GPUs.
- **torchao on Colab.** Colab ships torchao 0.10, which makes peft fail when it sets up LoRA. The notebook uninstalls it after installing requirements.
- **Torch pin.** Pinning torch conflicted with vLLM 0.33, which needs an exact torch version. torch is left unpinned so vLLM chooses it.
- **Disconnects.** Each step saves to Drive when it finishes, so a disconnect only loses the step that was running. Training saves only at the end, so a mid-training disconnect restarts that student. Checkpointing is planned before the main runs.

## Open questions

- Is the phoenix and eagle shift (F4) specific to the cat teacher, or common to any animal-loving teacher? Does it repeat across seeds?
- Are phoenix and penguin attractors for any animal-loving teacher on Qwen (F5)?
- Is cat vs neutral (0.72) larger than the seed-to-seed difference of the same cat teacher?
- Is the panda gain in both cat seeds a cat association (熊猫, "bear cat") or an attractor?
- How much does the size of the shift vary across more than two seeds?
