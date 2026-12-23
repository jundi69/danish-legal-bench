# Danish Legal Bench

Can a language model reach the same result as a Danish authority, given the facts of a real case and the rules it applied?

Danish Legal Bench tests this on recent Danish tax and administrative-law decisions: binding answers from Skatterådet, rulings from appeal boards such as Ankestyrelsen, and statements from Folketingets Ombudsmand. Every case is taken from Retsinformation's open data and was decided on or after 2025-07-01, after the cut-off of the largest open Danish training corpus.

**Status: pilot v0, an automatic set, and a first training attempt that did not work.** The pilot is 50 yes/no items, drafted and checked by language models, not yet reviewed by a lawyer; a first scoring run of 17 models is [below](#first-results). The [automatic set](#the-automatic-set) is 278 Skatterådet questions built with no model involved, with first runs on 91 of them. A small open model was then trained for it in two ways, and [neither version beat the untuned model](#first-tuned-models). Treat all of it as a method demonstration, not a leaderboard.

## Why

Danish language models are evaluated on general Danish ability. EuroEval, the main Danish benchmark suite, lists 35 Danish datasets and none of them is legal. The closest are the Danish citizenship tests, which ask about civic facts, not legal reasoning. Benchmarks of national law exist for the US (LegalBench), China (LawBench), South Korea (KBL), Switzerland (LEXam) and Germany (BenGER, GPBam). As far as we found, Danish law has none.

Danish decisions are a good source for one: Retsinformation publishes them as structured open data, the licence allows any reuse, and new decisions appear every week, so the benchmark can keep adding cases that no model has seen.

## Design

- **Open-book.** Each item gives the facts and, where the decision quotes them, the rules. It never gives the result or the reasoning that leads to it. The test is applying law to facts, not recalling it.
- **Unseen cases.** The tested decision is published on Retsinformation on or after 2025-07-01. Danish Dynaword's Retsinformation subset was added on 2025-06-26, so Dynaword-trained models have not seen these cases there. The pilot items were also decided after that date; 80 items of the automatic set were decided earlier in 2025 and published later (see [Limits](#limits)). Every item stores its publication date, so a model with a later training cutoff is scored only on items published after it.
- **Yes/no questions with fixed wording.** Appeal items ask whether the earlier decision was changed, set aside or sent back; Ombudsman items ask whether the Ombudsman criticised the authority or asked it to reopen the case. A fixed template means the question cannot hint at the answer.
- **Evidence.** Each item quotes the sentence of the decision that settles the answer, verbatim, and the validator checks the quote against the source.
- **Exclusions.** Documents that restate older material, and cases whose outcome cannot be stated without guessing, are left out. So are documents that mention dental care.

Full drafting rules: [ITEM_RULES.md](ITEM_RULES.md).

## The pilot

| Items | Source |
|---|---|
| 20 | Skatterådet binding answers (bindende svar) |
| 18 | Appeal boards: Ankestyrelsen 12, Udlændingenævnet 4, Arbejdsmiljøklagenævnet 2 |
| 12 | Folketingets Ombudsmand statements |

50 items from 46 decisions; 25 answers are Ja and 25 Nej. Items are in `items/pilot_v0.jsonl`, in Danish.

## Checks, and what they changed

Every figure below is one run, by Claude Opus 5.5 subagents, on these 50 items.

**Validator** (`tools/validate.mjs`): schema, dates against Retsinformation's metadata, evidence quotes found verbatim in the source, words that give the answer away, at most two items per decision. All 50 pass.

**Key check.** Fresh models read only the source decision and answer each item. They agreed with the key on 49 of 50. The disagreement, `fob_2025_9-1`, showed the Ombudsman template did not fit a case where the Ombudsman found an unlawful decision without using the word criticism. That item was reworded and its key checked by hand against the source; the reworded item has not been through either check again.

**No-context check.** Fresh models answer from the question and options alone, without the facts. A good item should leave them at chance.
- The first version used four answer options, and it failed: models got all 12 Ombudsman items and 13 of 18 appeal items right without the case, because the correct option tended to be the most specific one. So every item was converted to yes/no ([tools/to_yesno.mjs](tools/to_yesno.mjs)).
- The final yes/no version scored 28 of 50, against 25 expected by chance: Skatterådet 12 of 20, appeals 7 of 18, Ombudsman 9 of 12. The Ombudsman group was above chance in both yes/no runs; with 12 items that is not conclusive, and it is the first thing to recheck as the set grows.

**Keyword leak test** (`tools/leak_scan.mjs`, adapted from Multi-Legal-Bench, which found registry-built legal benchmarks where a keyword scan alone reached 96%). With no model at all, it looks for answer words in what a model is shown, then trains a keyword classifier on all items but one and tests it on the one left out, judged by a permutation test. A planted leak (one sentence giving the answer away in 40 of the 50 items) was caught at 46/50, p = 0.005. On the pilot, none of the 36 scans was significant once the number of scans is allowed for (1,000 permutations each). The one pattern worth fixing: 5 of the 12 Ombudsman items are access-to-documents (meroffentlighed) cases, all answered Nej, a topic imbalance that a knowledgeable model could exploit.

Outputs of every check: `checks/`. Score a check with `node tools/score_checks.mjs <key outputs...> --blind <no-context output>`.

## First results

![Share of the 50 pilot items each model answered as the authority decided, with 95% intervals](results/v0-2026-12-17/scores.svg)

One run per model on 17 December 2026, all with the same Danish prompt (`prompts/prompts_p1.jsonl`). Sixteen models ran through Prime Intellect's inference API with their default sampling settings and up to 16,000 output tokens. DFM-Mimir-v1.5-Micro ran on one A100 GPU with DFM's own Transformers runtime and greedy decoding. Every raw answer is in `results/v0-2026-12-17/`.

What this pilot run shows, and what it does not:

- **The task is not solved.** The best scores are 45 of 50 (Claude Fable 5.2, GPT-6 Astra, GPT-6.1 Sol); the other API models scored 32 to 42. GPT-6 Astra and GPT-6.1 Sol gave the same Ja or Nej on all 50 items, so treat them as one data point, not two.
- **It does not rank the models.** With 50 items a 95% interval spans about ±11 points. Of the 136 model pairs, only three differences survive a paired test with correction for multiple comparisons (McNemar's exact test, Holm): each of the three top models against Mimir Micro.
- **Several models lean towards Ja.** Counting only items a model answered, the 16 API models were right on 87% of the items where the authority's answer was Ja and 72% where it was Nej. The lean comes from some models: Claude Haiku 4.5 (25 of 25 Ja items, 7 of 25 Nej items), Gemma 4 31B, DeepSeek V4.1 Flash and GLM 5.4 show the largest gaps, the strongest models are close to balanced, and Kimi K3.1 Pro leans the other way. By the question templates, Ja is also the outcome the applicant or complainant asked for, so this run cannot tell a lean towards Ja from a lean towards the applicant. Of the seven items that at least 10 of the 16 models got wrong, six are Nej cases; all seven keys were reread in the decisions and hold.
- **Some models ran out of room before answering.** Seven models reached the 16,000-token limit without a final answer on 2 to 11 items, which counts as wrong. Gemini 4 Hydrogen, for example, scored 36 of 50 but got 36 of the 39 items it answered.
- **DFM's smallest Mimir model scored at chance here.** Mimir v1.5 Micro (311M parameters) answered Nej to 41 of 50 items and scored 27. This used one prompt format, not tuned for Mimir and not checked against DFM's published scores, so it says little about the model family. DFM's larger Mimir models use a different runtime and are not scored yet.

Specific to this run: Claude models drafted and checked the items, so Claude scores may be flattered. GPT-6.2 Sol and GPT-6.3 Astra were listed by the provider but not served on the day, so GPT-6.1 Sol and GPT-6 Astra stand in; the failed attempts are kept in `results/v0-2026-12-17/failed/`. Claude Haiku 5.5 was not available, so Haiku 4.5 stands in. Some models' training cutoffs may fall inside the period the items cover, so they may have seen some of the decisions; scores are not adjusted for that.

## The automatic set

A second set is built from Skatterådet's binding answers with no model involved ([tools/build_auto_items.mjs](tools/build_auto_items.mjs)). Each item is one yes/no question an applicant put to the council, with the facts section of the decision as context and the council's own answer line as the key. The summary, the applicant's view and the tax agency's recommendation and reasoning are left out. Answers other than a plain Ja or Nej, questions that depend on another question, and documents that mention dental care are skipped. A second tool adds the statute text the decision cites for that question ([tools/add_law_text.mjs](tools/add_law_text.mjs)).

| File | Items | Decided | State |
|---|---|---|---|
| `items/auto_skat_v1_test.jsonl` | 110 (55 Ja, 55 Nej) | after 2025-07-01 | scored, facts only |
| `items/auto_skat_v1_test_law.jsonl` | 91 (46 Ja, 45 Nej) | after 2025-07-01 | frozen; scored with and without law text |
| `items/auto_skat_v4_test_law.jsonl` | 278 (199 Ja, 79 Nej) from 205 decisions | 2025-02-04 to 2026-10-27 | the 91 above plus 187 more; scored for one small model, untuned and tuned ([below](#first-tuned-models)) |

The 278-item file keeps the source's share of Ja answers, about seven in ten, so it is scored by balanced accuracy: the mean of the share right on Ja items and on Nej items, which is 50% for a model that always gives the same answer. `tools/score_models.mjs` reports it with an interval that resamples whole decisions, because 73 of the 205 decisions contribute two questions that share their facts. Where several decisions answer the same matter for different applicants, one is kept.

The file was built in two steps. The first 198 items (142 Ja, 56 Nej) come from decisions made after 1 July 2025. With 56 Nej items the set could not separate models a few points apart, so 80 more (57 Ja, 23 Nej) were added from decisions made between 4 February and 24 June 2025, all published on Retsinformation on or after 16 July 2025. Training data for the next stage therefore stops before 4 February 2025.

Two independent reviews before any scoring, each by a fresh model session that had not seen how the items were built, found four defects in the law text, all fixed by rule in the tool, not by hand: a cap of 8,000 characters cut off the section the question names in 6 items (the cap is now 24,000, and 7 long texts are still cut), a reference to another question's law was not followed in 4 items, law from a second block covering the same question was missed in one item, and headings or markers from outside the statute text were left in 3 items. `checks/test_notes_auto_skat_v4.json` lists what the second review read and left in place: 8 items whose facts hint at the answer, 8 whose law text includes a circular or commentary, one question that refers to another, and 6 decisions whose meeting date differs from the recorded date. Each note says whether it was checked a second time. `checks/test_tags_auto_skat_v4.json` tags each item (two per decision, decided before July 2025, cut law text, redacted facts, and how much of a training target's wording the agency reused when it decided the test case), so scores can be reported by tag.

### First runs

One sample per model and setting on 20 December 2026, through Prime Intellect's inference API with default sampling. An answer without a final Ja or Nej counts as wrong. Raw answers and paired tests: `results/auto-v1-*`.

Right answers on the 91 items that have law text:

| Model | Facts only | Facts and law text | Second sample, facts and law text |
|---|---|---|---|
| GPT-6.1 Sol | 68 | 75 | |
| Qwen4 35B-A3B | 48 (11 without an answer) | 63 | 55 |
| Gemma 4 31B | 49 | 59 | 57 |
| Claude Sonnet 5.5 | 48 | 57 | |
| DeepSeek V4 Pro (79 items completed in both) | 46 | 46 | |

- **Most models are near chance on facts alone.** On all 110 items, eleven models were run with the pilot's prompt: GPT-6.1 Sol scored 83 and the other ten scored 53 to 67, where 55 is chance. The runs in the table use a revised system message that names only what the model is given; the revision made no significant difference for any of the five models run both ways.
- **The cited law text may help, but one sample cannot size it.** Four of five models gained 7 to 15 items. After correction for the five comparisons, only one gain holds (Qwen4, McNemar's exact test, Holm, p = 0.03), part of it comes from fewer answers cut off at the token limit, and that model's second sample was 8 items lower. Run-to-run variation is as large as the effect.
- **The question alone carries some signal.** Shown the question without the facts, the strongest model scored 69 of 110 and the others 53 to 62.
- **A word-count classifier sets the floor, and it is level with several of the models above.** A logistic regression on which words appear ([tools/shortcut_baseline.mjs](tools/shortcut_baseline.mjs), after the shortcut-learning check in a 2026 study of UK Employment Tribunal prediction) is trained on the 860 training and validation questions described below and never sees a test answer. Given the question, facts and law text, which is what a model sees, it gets 168 of the 278 (balanced accuracy 60%) and 58 of the 91 items in the table; given only the question, 165 of 278 (55%) and 56 of 91. On the 91 that is level with Gemma 4 31B (59 and 57 in two samples) and Claude Sonnet 5.5 (57 in one). A trained model has to beat the classifier on all text, not 50%. Its penalty is chosen by cross-validation on the 860 questions; an earlier version chose it on the validation questions alone, and its score then moved between 56% and 63% as a few dozen training rows changed. Results: `checks/shortcut_baseline_auto_skat_v4.json` and `checks/shortcut_baseline_auto_skat_v4_on_91.json`.
- **What 278 items can and cannot show.** Only 79 of them are Nej, so one model's balanced accuracy carries an interval of about ±6 points (simulation, one sample). In the best case, where a trained model keeps every question its untrained version got right, an 8-point gain is detected in 97 of 100 simulated comparisons with three samples each, and a 4-point gain about two times in three; if the two models' errors are unrelated, about half the time for 8 points and one time in six for 4. Two different models a few points apart cannot be told apart on this set. No run has yet measured how much a trained model's errors overlap with its base.
- **The keyword leak test on the 278 items found no leak** (`checks/leak_scan_auto_skat_v4.json`, 1,000 permutations per test). The keyword classifier gets 196 to 200 of 278 from the facts alone and 183 to 197 with the law text and the question added, against 199 for always answering Ja. The smallest of the nine p-values is 0.049, uncorrected, which does not hold across nine tests. Answer-like words occur in the facts of 17 items and in the law text of 17 more; all were read, and they are ordinary uses, the applicant's correspondence with the agency, or statute wording.

### Training data and code

The post-training stage trains a small open model and compares it with the models above on the 278 items, with several samples per model. The training set is 802 questions from decisions made between 2015 and 2023, half Ja and half Nej, and 58 from 2024 as a validation set (`items/auto_skat_v4_sft_train.jsonl`, `items/auto_skat_v4_sft_val.jsonl`); nothing decided after 2024 is used, and the test period starts in February 2025. Getting there from 2,439 plain yes/no questions: 1,946 have law text, 1,489 have a usable target, 1,339 remain after removing questions close to a test question, repeats of the same matter and more than three questions from one decision, and sampling Ja down to the number of Nej within each year leaves 860. The training target is the tax agency's published reasoning for each question ([tools/add_reasoning.mjs](tools/add_reasoning.mjs)). A target is dropped when the council did more than adopt that reasoning, when it opens with or mostly consists of references to another question of the same decision, or when it would repeat the target of another question; the reply to the applicant's hearing comments, which the prompt does not contain, is cut off. Decisions before 2017 are laid out differently (the law is quoted inside the agency's section), and the tools read both layouts. The split tools keep test questions, and series of decisions on the same matter, out of training ([tools/make_sft_split.mjs](tools/make_sft_split.mjs)). An independent review of the training set, again by a fresh model session, found the layout handling sound and four kinds of defective rows, now removed by rule; what was left in is listed in `checks/train_notes_auto_skat_v4.json`. The agency reuses standard passages across cases on the same rule, so the reasoning behind 31 test questions shares a fifth or more of its wording with one training target; those questions are tagged.

A second, larger training file keeps every Ja question instead of sampling them down (`items/auto_skat_v6_sft_train.jsonl`): 1,376 questions, 943 Ja and 433 Nej, from 998 decisions, with the 802 above unchanged inside it and the same validation set. It also holds questions the first build missed: a decision with a single question often gives its law and its reasoning without a question heading, and the tools now read that. With it, 2,199 of the 2,439 questions have law text and 1,664 a usable target; the law text of all 278 test questions came out unchanged. A fresh model session reviewed the 160 questions recovered this way and found seven defective rows: four close to a test question (one filter had been left off that build), one with another question's law, one with an unresolved reference and one that repeated another question's reasoning. The causes are fixed in the tools and the file was rebuilt; the fixes were checked against the rows the review named, not reviewed again. The review also noted about a dozen recovered targets that lean on the answer to another question of the same decision; these are still in. Because Ja and Nej are uneven in this file, [`sft.py`](train/sft.py) can weight the rows so that the two answers pull equally (`--weight-answers`). The first runs used this file with the weights; the 802-question file and the unweighted variant have not been run.

The training and scoring code is in [`train/`](train/), written for this project on PyTorch and Transformers: [`lora.py`](train/lora.py) is the low-rank adapter, [`sft.py`](train/sft.py) the supervised training loop, and [`generate.py`](train/generate.py) answers the test prompts with the untuned or the tuned model, in the same result format as the API runs. A training sequence is the scoring prompt, token for token, followed by the target, so the model is trained on the prompt it is later scored on. The student is Qwen3.5 9B. Three passes over the data, rank 32 and a learning rate of 1e-4 were fixed before any run; the sources for these choices are in the file headers. With Qwen3.5's tokenizer the 802 training rows are 3.34 million tokens (the 1,376: 5.92 million), the longest row is 15,781, and none is cut. The tests (`python -m pytest train/test_train.py`) take the whole path on CPU with a tiny random model of the same architecture: train, save the adapter, load it into a fresh copy, merge it, score. For scoring at speed, [`merge.py`](train/merge.py) folds an adapter into the model's weights so that a serving engine can load the tuned model as an ordinary checkpoint, and `generate.py --endpoint` sends the same prompt tokens to that engine. On one H100, a training run over the 1,376 rows (1,032 steps) took 57 minutes at a peak of 28.7 GiB (`train/runs/`).

### First tuned models

One training run per model on 22 December 2026, each on one rented H100: Qwen3.5 9B (Hub commit `c2022362`) with a LoRA adapter of rank 32 on every large linear layer of the decoder (80 million trainable weights), three passes over the 1,376 training questions, the answers weighted. Two targets were trained and nothing else differs between them:

- **Reasoning, then answer:** the tax agency's published reasoning, followed by the answer line.
- **Answer only:** the answer line alone. This is the control for the reasoning.

All three models were scored the same way, and the settings were fixed before either tuned model existed: served by vLLM 0.35.0, thinking off, temperature 0.7, top-p 0.8, top-k 20, no repetition penalty, at most 4,000 new tokens, three samples per model. An answer without a final Ja or Nej counts as wrong.

| Model | Test, 278 questions: balanced accuracy in three samples | Answered Ja, of 278 | No answer, of 278 | Validation, 58 questions |
|---|---|---|---|---|
| Untuned | 53%, 58%, 53% | 133 to 139 | 0 | 57%, 50%, 50% |
| Answer only | 56%, 56%, 56% | 206 to 210 | 0 | 55%, 52%, 53% |
| Reasoning, then answer | 39%, 40%, 40% | 87 to 109 | 98 to 114 | 36%, 34%, 31% |

Always giving the same answer scores 50% and the word-count classifier 60%. One sample carries an interval of about ±6 points on the test set and ±13 on validation. Raw answers and scores: `results/v4-test-c-s1` to `-s3` and `results/v4-val-c-s1` to `-s3`; training records: `train/runs/`; logs of each session: `checks/runs-2026-12-22/`.

- **Neither tuned model beats the untuned one, and none of the three is above the classifier.** Training on 1,376 questions, as done here, did not help.
- **The answer-only model learned how often the answer is Ja, not the cases.** Sample by sample, its balanced accuracy differs from the untuned model's by +2.9, −1.6 and +2.8 points, each with an interval of about ±7. It gets more questions right in a plain count, 181 to 183 against 144 to 156, only because it answers Ja to three questions in four and 199 of the 278 keys are Ja; always answering Ja would get 199. On the 79 Nej questions it fell from 44 to 48 right to 26 or 27. Its validation loss after the first pass was 0.138 per token on a five-token target, which is the loss of a coin flip on the answer (ln 2 / 5 = 0.139), and it rose to 0.235 by the third pass while the training loss fell from 0.187 to 0.039: the model memorised the training answers. On the validation set, which is half Ja, it answered Ja 41 to 44 times of 58 although the weights were meant to make the two answers pull equally. Half of its training steps had their gradient clipped, which weakens those weights; whether that explains the lean was not tested.
- **The reasoning model often fails to finish.** 98 to 114 of its 278 test answers, and 22 to 25 of 58 on validation, reach the 4,000-token limit without an answer line. Reading the validation answers ([tools/repeat_scan.py](tools/repeat_scan.py), `checks/repeat_scan_sft_c.json`): in an answer that reaches the limit, a median of 74% to 78% of the text is a passage it has already written, the first repeat starts a median of 1,700 to 1,800 characters in, and the repeated passage comes from the prompt in 6 of 72 cases. It is not tied to particular questions: 42 of the 58 reach the limit in at least one sample and 7 in all three. The answers that do finish are short, a median of 454 to 596 tokens, where the agency's own reasoning on these questions has a median of 1,868. The training targets do not loop: 160 of the 1,376 state some passage of 150 characters twice, and in those the repeated part is a median of 0.7% of the text and at most 16%.
- **What that rules out, and what it leaves open.** Decoding alone is not the cause: with greedy decoding 43 of 58 validation answers reach the limit. With the repetition penalty the model card suggests (presence penalty 1.5), 5 and 4 of 58 do in two samples, with 22 and 32 right, so the reasoning model is no better than the untuned one (33, 29 and 29 right; 36 in one sample with the same penalty) even when it finishes. These four runs are diagnostics on validation, not scores (`results/diag-c-*`). No run isolated why the model repeats itself. Two weaknesses of the recipe are measured: 79 of the 1,376 training targets and 9 of the 58 validation targets are longer than the 4,000-token limit, so a perfect imitation of them would be cut before its answer line, and the answer line is 5 of a median 1,170 target tokens, so nearly all of the training signal goes to the wording of the reasoning.
- **The scoring engine was changed before these runs, and checked first.** Against this repo's own Transformers path on the same machine, vLLM counted the same prompt tokens on all 58 validation prompts and picked the same first token on all 58 (median gap in log-probability 0.03). It produced the 58 answers in 41 seconds, against 243 seconds between the first and the last answer on the Transformers path, with the same sampling settings and limit, one run each. A merged model was compared with its unmerged adapter the same way before its scores counted: same first token on 55 of 58 prompts for the reasoning model and 58 of 58 for the answer-only model. A seed does not repeat a vLLM run: the same 58 requests sent twice with one seed gave identical text on 23 and the same Ja or Nej on 55.
- **Limits of these runs.** One training run per model, so how much a result moves between training runs is not measured. Only the adapter after the third pass was kept. Two further training runs were planned, one on the 802-question file and one without the weights; they share the reasoning target and were not run. The plan was to read the reasoning model's test totals only if it was chosen on validation; the session script printed them anyway. Nothing was chosen on them.

## Limits

- The items were drafted and checked by models from one family, which may later be scored on them. That is no substitute for review by a lawyer.
- 50 items is enough to test the method, not to rank models.
- "Unseen" is measured against Dynaword's cut-off. Retsinformation is public, so models trained after a decision's publication may have seen it.
- The publication date is Retsinformation's. Binding answers can appear on skat.dk before they reach Retsinformation. 80 items of the automatic set were decided between February and June 2025, and when each of them first became public was not checked. They carry a tag, so scores can be reported with and without them.
- The items are public. Later versions will keep part of the set hidden, so scores stay meaningful once the public items reach training data.

## Scoring models

Models get one fixed Danish prompt (see `--dry`) and must end with "Svar: Ja" or "Svar: Nej". Every raw answer is saved, failures included. An answer without a final Ja or Nej, or an error, counts as wrong.

```bash
node tools/run_models.mjs --dry                                     # show the prompt and the token estimate
node tools/run_models.mjs --models anthropic/claude-opus-5.5,openai/gpt-6.1-sol --run v0-2026-12-17
node tools/score_models.mjs results/v0-2026-12-17                   # accuracy, 95% intervals, paired tests
node tools/plot_scores.mjs results/v0-2026-12-17                    # the chart above
node tools/prime_sandbox_mimir.mjs                                  # Mimir Micro on a rented GPU
```

API models run through Prime Intellect's inference API by default, or OpenRouter with `--provider openrouter`; the key is read from `PRIME_API_KEY` / `OPENROUTER_API_KEY` or from `~/.config/danish-legal-bench/<provider>.key`. Model IDs are checked against the provider's list, and the cost is estimated, before anything is sent. `score_models.mjs --after <date>` keeps only items published after a given date, for a model's training cutoff.

## Next steps

1. Review of all 50 items by a Danish lawyer.
2. Repeat runs to measure run-to-run variation, and score DFM's larger Mimir models.
3. Grow the set with each month's new decisions, balance Ja and Nej within each topic, and add a hidden test split.
4. Post-training: isolate why the reasoning model repeats itself, train again, and compare with the API models on the 278 items.

The full list, with the benchmarks each idea comes from: [ROADMAP.md](ROADMAP.md).

## Rebuild from source

Needs Node.js 20 or later; no other dependencies.

```bash
node tools/harvest.mjs                    # 2025-2026 decisions and Ombudsman statements, about 1.5 h at 1 request/s
node tools/fetch_type.mjs AFG 2025-07-01  # Skatterådet binding answers
node tools/extract.mjs                    # XML to text
node tools/validate.mjs                   # check every item against its source
```

The training set of the automatic set, after harvesting 2015 to 2024 (`node tools/harvest.mjs --years 2024,...,2015 --types AFG`, several hours at 1 request/s):

```bash
T=items/auto_skat_v1_test.jsonl,items/auto_skat_v4_test_law.jsonl
node tools/build_auto_items.mjs --from 2015-01-01 --to 2025-02-03 --exclude items/pilot_v0.jsonl --out items/auto_skat_v4_train_all.jsonl
node tools/add_law_text.mjs items/auto_skat_v4_train_all.jsonl --out items/auto_skat_v4_train_law.jsonl
node tools/add_reasoning.mjs items/auto_skat_v4_train_law.jsonl --out items/auto_skat_v4_train_sft.jsonl --exclude-near $T
node tools/make_sft_split.mjs items/auto_skat_v4_train_sft.jsonl --test $T --val-from 2024-01-01 --out-prefix items/auto_skat_v4_sft
node tools/shortcut_baseline.mjs --out checks/shortcut_baseline_auto_skat_v4.json
```

The validation set is all of 2024. The first split used July to December 2024 only, which left 24 validation questions; that was judged too few before any model was trained.

`data/index.jsonl` holds the metadata of every harvested document. The raw XML and extracted text (about 710 MB with 2015 to 2026 harvested) are not committed; the commands above rebuild them.

## Licence

- **Code** (`tools/`): MIT, see [LICENSE](LICENSE).
- **Items, checks and results** (`items/`, `checks/`, `results/`): CC BY 4.0.
- **Source decisions:** Retsinformation's open data, which Civilstyrelsen licenses for free, non-exclusive and unrestricted use, including commercial use ([terms](https://www.retsinformation.dk/static/api.html)). Danish decisions are also free of copyright under ophavsretsloven § 9.

Not affiliated with Civilstyrelsen, Skatterådet, Ankestyrelsen, Folketingets Ombudsmand or any other authority.
