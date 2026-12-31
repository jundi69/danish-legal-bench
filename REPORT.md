# Danish Legal Bench: full report

Every experiment in this repository, with how it was measured, what limits it and where the records are. The short version is the [README](README.md).

**On this page:** [Summary](#summary) · [The task](#the-task-in-one-example) · [Fair scoring](#why-a-yesno-question-is-hard-to-score-fairly) · [Fine-tuning](#teaching-a-small-model-the-task) · [Looking up the law](#letting-the-model-look-up-the-law) · [Look-up results](#look-up-training-results-on-358-questions) · [Verdict training, added text, Danish models](#three-further-tests-on-the-358-questions) · [Larger models](#how-larger-models-do) · [Reproduce it](#reproduce-it) · [Limits](#limits)

## Summary

**Setup.** The questions are yes/no questions from published Danish decisions, mostly binding tax rulings, and the key is what the authority decided. One small open model, Qwen3.5 9B, is tuned with LoRA adapters: small trained add-ons to a frozen model. In the *look-up* setting the model gets no law and searches the statutes itself with three tools. Look-up results are scored on 358 questions (179 Ja, 179 Nej) kept out of that training; 249 of them share no ruling with any training question. Figures are means of three sampling passes unless noted.

**Main results.**

| Qwen3.5 9B | Right, 358 | Right, 249 |
|---|---|---|
| *Word counting, no model* | *58.1%* | *53.8%* |
| Untuned, law handed over, no tools | 59.9% | 58.5% |
| Untuned, look-up tools | 48.1% | 43.9% |
| Tuned on look-up examples, look-up tools (eleven adapters) | 55.9% to 60.1% | 52.5% to 56.9% |
| Tuned, then reinforcement learning | 53.1% | 53.4% |

- With the tools, tuning helps the model finish. Every tuned model scores above the untuned model with the same tools, by 7.7 to 11.9 points, and every 95% range is above zero. Most of that is answering at all: the untuned model gives an answer in 84% of its attempts, the tuned models in 97% to 100%, and a missing answer counts as wrong. With a missing answer counted as half right, what a coin would get, the mean gain of the eleven falls from 9.4 to 1.8 points (range −1.5 to +5.4). Better deciding is not established.
- Tuning on look-ups is not shown to pass handing the law over. The eleven tuned models are on average 2.3 points below the untuned model that gets the applied law in its prompt (range −6.7 to +2.3), and none orders the questions better on the 249.
- A word counter is at the same level. A naive Bayes classifier on the words of facts and question scores 58.1% when its cut is set at the middle of the scoring set, and 55.3% with its own cut.
- What the model reads changed; whether it answers right did not follow. The share of attempts that open a provision the agency lists rose from 32% to between 51% and 64%. Attempts that open one are not right more often than attempts that do not.
- Reinforcement learning lowered the score in the one run made, with no control run. About half of the fall is missing answers.
- Training on the verdict alone gives a modestly better ranking of the questions when four trainings are averaged: 0.685 against 0.603 for the untuned model on 834 questions (0.5 is a coin; gain +0.082, range +0.032 to +0.130). The average was named before these trainings ran. On the 256 questions never scored before, the gain is +0.042 and its range includes zero (−0.058 to +0.145).
- Scores near 60% are not the ceiling: GPT-6.1 Sol reaches 79.8% balanced accuracy on the 278 test questions, against 54.6% for the untuned Qwen3.5 9B.
- Giving the model the texts the authority cites did not hold up as a gain. Summaries of the cited rulings added 6.6 points (range +0.2 to +13.3) under a heading that said the authority cites them, and 1.8 points (range −4.2 to +8.3) under a neutral one. All cited texts that could be collected, with guidance, bill notes and EU judgments, added 0.3 (range −4.8 to +5.5).
- No Danish model tested scores above the untuned Qwen3.5 9B. Seven were scored on the 232 questions all of them can hold, with a prompt that was not fitted to them. For four of the seven the difference may be chance.

**Ablations.**

| What was varied | Values | Outcome |
|---|---|---|
| Training target (first experiment, 278 test questions, law in the prompt) | answer only; the agency's reasoning, then the answer | 56% and 39% to 40%, against 53% to 58% untuned |
| Verdict-only training read by ranking (278 older and validation questions) | trained on 1,376 questions; on 1,099 | 0.674 and 0.619, against 0.599 for the untuned model's sampled answers; a hint, not established |
| Verdict-only training, new run without the scoring questions (358 questions, ranking) | 1,395 questions three times; 3,871 questions once | 0.670 and 0.684, against 0.627 untuned; both gains include zero |
| Verdict-only training, four new runs, average named beforehand (834 questions, ranking) | 1,395 questions twice, two seeds; 3,583 questions once, two seeds | 0.685 against 0.603 untuned (+0.032 to +0.130); on 256 new questions +0.042 (−0.058 to +0.145) |
| Reasoning written by a stronger model (220 older questions) | teacher's text and answer; answer only | 61.4% and 56.8%, a tie |
| Law in the prompt (untuned, 300 training questions) | none; the applied provisions; five keyword hits | 172, 184 and 181 right of 300, ties |
| Text added to the prompt (untuned, law already in it) | the agency's paragraphs on law and practice; cited earlier rulings; the agency's full reasoning | +4.5 points (312 questions, not retested); +6.6 points, then +1.8 under a neutral heading (203 questions); 58.7% to 93.7%, but that text often gives the outcome away |
| Where the added text comes from (untuned, neutral heading) | all cited texts we hold; five rulings, three guidance passages and two bill notes found by search; the same amount of unrelated text | +0.3 points (287 questions); −1.0; −2.9 (358 questions); no range excludes zero |
| Another model, same prompt (232 questions) | three Munin and four Mimir models | 47.8% to 58.2%, against 61.5% for the untuned Qwen3.5 9B |
| Number of look-up examples | 96, 190, 292, 343, 402, 744 | right answers 55.9% to 60.1% with no trend; provisions opened rise up to 402 |
| Who wrote the examples | one open 35B teacher; two open teachers; plus a closed model | no gain in right answers; with the closed model's examples the student searches less and cites more precisely |
| Length of the examples | no cap; at most 6 rounds | attempts that hit the round limit fall from 31.2% to 7.9% |
| Repeated trainings of one recipe | 190 examples three times; 744 examples three times | results span 3.4 and 2.5 points |
| Private reasoning before the answer (untuned, law in the prompt) | off; on | 59.9% and 58.1% |
| Reinforcement learning after tuning | 12 updates | 60.1% to 53.1%; with missing answers as half right, −3.9 points (range −8.1 to +0.3) |
| A search tool over earlier rulings | statute tools; statute and ruling tools | +4.5 points for one tuned model (range +0.3 to +8.4, one run) |
| Reading the untuned model's inner state | a linear classifier on hidden states | orders the questions about as well as the model's own answers (0.653 against 0.637; 0.5 is a coin) |

Each row is explained below, with how it was measured and what limits it.

## The task in one example

In Denmark anyone can ask the tax authorities for a *bindende svar*, a binding ruling: "if I do this, will it be taxed?" The principled cases are decided by Skatterådet, the national tax council, and the rulings are published. Each question becomes one item.

This pair comes from the validation set. A small waterworks asked two questions in the same case. In short, it wants to plant forest to protect its groundwater, with a public grant, and to put up solar panels that in some months will make more power than it uses.

| Question to Skatterådet | In English | Answer |
|---|---|---|
| Kan Skatterådet bekræfte, at der ikke opstår skattepligt i forbindelse med modtagelse af tilskud fra Landbrugsstyrelsen i forbindelse med skovrejsning? | Is the forest grant free of tax? | **Ja** (yes) |
| Kan Skatterådet bekræfte, at der ikke opstår skattepligt ved, at der er overskudsproduktion af el ved etablering af solcelleanlæg? | Is the surplus solar power free of tax? | **Nej** (no) |

The facts are the same, and so is the law: *selskabsskatteloven* (the corporation tax act) § 3 exempts waterworks like this one. The answers differ because one sentence in that provision takes income from producing electricity out of the exemption. Finding that sentence and applying it is the skill being tested.

A model gets the facts and the question, usually also the statute text the authority applied, and must end with the line `Svar: Ja` or `Svar: Nej`. It is never shown the result, the tax agency's reasoning or the applicant's arguments. (Items `auto_retsinfo_2024_9333-1` and `-2` in [`items/auto_skat_v4_sft_val.jsonl`](items/auto_skat_v4_sft_val.jsonl).)

| Set | Questions | Decided | Used for |
|---|---|---|---|
| Test | 278 (199 Ja, 79 Nej) | February 2025 to October 2026 | final scores only |
| Validation | 58 (29 Ja, 29 Nej) | 2024 | comparing versions, reading errors |
| Training | 1,376 (943 Ja, 433 Nej) | 2015 to 2023 | training |
| Scoring set of the look-up trainings | 358 (179 Ja, 179 Nej) | 2015 to 2024 | the 58 validation questions and 300 training questions kept out of all look-up training |

Test and validation figures are never mixed in one table or chart on this page.

## Why a yes/no question is hard to score fairly

A coin gets half of all yes/no questions right, so small mistakes in scoring look like skill. These are the guards used here.

**Class balance.** In the test set 199 of 278 answers are Ja. A model that always says Ja gets 72% right and knows nothing. *Balanced accuracy* is the average of the share right on Ja questions and the share right on Nej questions, so always giving the same answer scores 50%.

**Parse rule.** The last `Svar: Ja` or `Svar: Nej` line counts. No such line counts as wrong, so a model cannot gain by failing to answer. The cost is that a wrong decision and a missing answer look alike in the score, which is why missing answers are always reported beside it.

**Shortcut baseline.** Some words go with Ja and some with Nej. A plain logistic regression on which words appear ([`tools/shortcut_baseline.mjs`](tools/shortcut_baseline.mjs)) reaches 59.8% balanced accuracy on the 278 test questions without any legal reasoning. That is the bar a trained model has to pass, not 50%.

**Leak scan.** A question can give away its own answer, for example when the facts quote the outcome. [`tools/leak_scan.mjs`](tools/leak_scan.mjs) looks for answer words and tests whether a few keywords predict the key better than shuffled keys do. On the 278 test questions it found no leak: the smallest of nine p-values is 0.050 before any correction for running nine tests ([`checks/leak_scan_auto_skat_v4_rng2.json`](checks/leak_scan_auto_skat_v4_rng2.json); an earlier run with a faulty random-number generator gave 0.049).

**Paired, with a range.** Two models are compared question by question on the same questions. The range shows how far the difference moves when the set of decisions is redrawn at random 2,000 times. Whole decisions are redrawn, not single questions, because two questions from one case share their facts, as in the example above. The ranges in the comparison with the teacher and on the read-out of the model's inner state redraw questions. If the 95% range includes zero, the result is a tie, and this page calls it one.

**Several samples.** The same model answers differently each time it is asked. The untuned model's three test samples run from 53.0% to 57.5%. A single sample could have shown a gain or a loss that is not there.

<details>
<summary>How small a difference can 278 questions show?</summary>

Only 79 of the test questions are Nej, so one sample of one model carries a range of about ±6 points in balanced accuracy. In simulations with three samples per model, an 8-point gain was detected in 97 of 100 comparisons in the best case, where the trained model keeps everything its untrained version got right, and about half the time if the two models' errors are unrelated. For a 4-point gain the figures are about two in three and one in six.

The best case does not hold here. By majority of three samples, the answer-only model kept 116 of the 149 test questions the untuned model had right, and gained 69 others.

</details>

## Teaching a small model the task

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/test_tuned_dark.svg">
  <img src="results/figures/test_tuned_light.svg" alt="Balanced accuracy on 278 test questions, three samples per model. Untuned 53.4, 57.5 and 53.0 percent. Fine-tuned on the answer only 56.3, 55.9 and 55.8. Fine-tuned on reasoning first 39.0, 39.7 and 39.7. Always giving the same answer scores 50, a word-count classifier 59.8.">
</picture>

*Test set, 278 questions, law in the prompt.*

**What an adapter is.** Fine-tuning normally changes all the weights of a model. LoRA leaves them frozen and trains a small extra matrix pair beside each large layer: here 80 million weights on a 9-billion-weight model. The trained part is a separate file, the *adapter*, that can be switched off or folded into the model. [`train/lora.py`](train/lora.py) writes it out from scratch.

Two versions were trained on the same 1,376 questions, with the same settings and one run each. Only the text to imitate differs:

- Answer only: the line `Svar: Ja` or `Svar: Nej`.
- Reasoning first: the tax agency's published reasoning, then the answer line.

Test set, 278 questions, three samples per model, statute text included in the prompt:

| Model | Balanced accuracy | Said Ja | No answer line |
|---|---|---|---|
| Untuned | 53.4%, 57.5%, 53.0% | 133 to 139 | 0 |
| Answer only | 56.3%, 55.9%, 55.8% | 206 to 210 | 0 |
| Reasoning first | 39.0%, 39.7%, 39.7% | 87 to 109 | 98 to 114 |
| *Word-count classifier* | *59.8%* | *155* | |

**The answer-only model learned to lean towards Ja.** In a plain count it looks much better: 181 to 183 right against 144 to 156. But always saying Ja would get 199. On the 79 Nej questions it fell from 44 to 48 right to 26 or 27. Sample by sample, its balanced accuracy differs from the untuned model's by +2.9, −1.6 and +2.8 points, and all three ranges include zero.

**Read by ranking, there is a hint of more than a lean.** A lean moves the score without changing which questions look more like a Ja than others. That order can be read without sampling: force the text `Svar:` and compare how likely the model finds Ja and Nej. This was done on 278 questions held out of the training, the 220 older ones described below and the 58 validation questions, for this model and for the answer-only model trained on 1,099 questions ([`readout_278.txt`](checks/runs-2026-12-27/readout_278.txt)). *Ranking* is 0.5 for a coin and 1.0 for a perfect order:

| 278 held-out questions | Ranking | Minus untuned, forced | Minus untuned, sampled |
|---|---|---|---|
| Untuned, forced to answer at once | 0.590 | | |
| Untuned, its own answers, share of Ja in three samples | 0.599 | | |
| Answer only, 1,376 questions | 0.674 | +0.084 (+0.014 to +0.148) | +0.076 (−0.000 to +0.145) |
| Answer only, 1,099 questions | 0.619 | +0.029 (−0.049 to +0.104) | +0.020 (−0.061 to +0.098) |
| *Word counting* | *0.602* | | |

The untuned model does not start an answer with `Svar:` by itself, so its sampled answers are closer to how it normally answers, though three samples order the questions only coarsely. Against those the first range ends at zero and the second includes it, and neither model is shown to beat word counting (+0.073, range −0.018 to +0.159 for the first). Leaving out 13 questions with a near-copy in the training data or a blemish in the facts changes little (+0.066, range −0.005 to +0.139, against the sampled answers). Each is one training, so this is a reason to repeat it, not a result. It was repeated on 29 December 2026, and the gain was not established. Four more trainings on 30 December gave a gain on 834 questions together, but not on the new ones alone ([below](#three-further-tests-on-the-358-questions)). The test set was not read this way.

**The reasoning model often never finishes.** Between 98 and 114 of its 278 answers hit the 4,000-token limit. On validation, where answers may be read, most of the text in such an answer (a median of 74% to 78%) is a passage it had already written. The answer line is 5 tokens out of a median of 1,170 in the training text, so nearly all of the training signal went into the wording of the reasoning. No run has isolated why it repeats itself.

**Shorter reasoning from a stronger model was a tie.** A larger model (GPT-6.1 Sol, the *teacher*) wrote short reasoning for the training questions. Two small models, the *students*, were then trained on the 1,099 questions the teacher got right at the first try: one on the teacher's text and the answer, one on the answer alone. On a separate set of 220 older questions, half Ja and half Nej, the first scored 61.4% and the second 56.8% by majority of three samples. The difference is +4.5 points with a range from −3.7 to +12.8 (p = 0.34), which is a tie. This student always finished its answers. These 220 questions are not the test set. The teacher's texts were taken out of this repository on 2026-12-25: the teacher is a closed model, and its provider's usage policy restricts using its output as training material for other models. No model trained on those texts is published, and the students' answers on the 220 questions are not in the repository either. The same closed model was used once more, on 2026-12-26, to write look-up examples for the 744-example trainings reported under [Look-up training: results on 358 questions](#look-up-training-results-on-358-questions). Those examples, and the adapters trained on them, are not in the repository and are not published; only their scores are reported.

<details>
<summary>More detail: settings, failure analysis and checks</summary>

- Settings, fixed before any run: three passes over the data, rank 32, learning rate 1e-4, rows weighted so that Ja and Nej pull equally. Answers were sampled with vLLM 0.35.0 at temperature 0.7, top-p 0.8, top-k 20, thinking off, at most 4,000 new tokens. One training run over the 1,376 questions took 57 minutes on one H100 at a peak of 28.7 GiB.
- Validation, 58 questions, statute text included, three samples: balanced accuracy 57%, 50%, 50% untuned; 55%, 52%, 53% answer only; 36%, 34%, 31% reasoning first.
- The answer-only model's loss on validation was that of a coin flip after the first pass (0.138 per token on a five-token target; ln 2 / 5 = 0.139), then rose to 0.235 while the training loss fell to 0.039.
- Decoding is not the only cause of the repetition. Always taking the most likely word makes it worse: 43 of 58 validation answers then reach the limit. With the presence penalty the model card suggests, 5 and 4 of 58 do in two samples, with 22 and 32 right, still no better than the untuned model's 33, 29 and 29 without a penalty. These are diagnostics, not scores (`results/diag-c-*`).
- The training texts do not loop. 160 of the 1,376 state some 150-character passage twice; in those, the repeated part is a median of 0.7% of the text ([`checks/repeat_scan_sft_c.json`](checks/repeat_scan_sft_c.json)). But 79 of them are longer than the 4,000-token limit, so a perfect imitation would be cut off before its answer.
- The serving engine was checked first. Against this repository's own Transformers path, vLLM counted the same prompt tokens and picked the same first token on 58 of 58 validation prompts. Each tuned model was checked the same way after its adapter was folded in: 58 of 58 for answer only, 55 of 58 for reasoning first.
- A slip. The plan was to read the reasoning model's test totals only if validation had selected it. The session script printed them anyway. Nothing was chosen on them.

Records: `results/v4-test-c-s1` to `-s3`, `results/v4-val-c-s1` to `-s3`, [`train/runs/`](train/runs/), `checks/runs-2026-12-22/`.

</details>

## Letting the model look up the law

In real work nobody hands over the right provision. In the look-up track the model gets the facts and the question, and three tools over a collection of 160 Danish laws, each shown in the latest version signed by the decision date.

**What a tool loop is.** A language model only writes text. In a tool loop, a program watches for a request in that text, such as "search for *vandforsyning*", runs it, pastes the result into the conversation and lets the model continue. The loop ends when the model writes an answer instead of a request.

```mermaid
flowchart TD
    Q["Facts and question<br/>(no law given)"] --> M{"Model:<br/>look something up,<br/>or answer?"}
    M -- "look up" --> T["law_search: find sections by keyword<br/>law_list_sections: list a law's sections<br/>law_read_section: read one section"]
    T -- "result is added to<br/>the conversation" --> M
    M -- "answer" --> A["Svar: Ja / Nej<br/>+ the provisions it relied on"]
    M -- "round limit reached" --> F["Told to answer now,<br/>tools switched off"]
    F --> A
    A --> S["Scored on the answer line.<br/>Provisions opened and cited<br/>are logged, not scored."]
```

**Does the law help at all?** This was asked first, on 300 of the training questions (150 Ja, 150 Nej), with the untuned model and one sample each. With the authority's own provisions pasted in it got 184 right, with nothing 172, and with the five best hits of one keyword search 181. The differences from "nothing" are +4.0 points (range −2.6 to +10.4) and +3.0 (range −3.6 to +9.5): both ties. So on this model a look-up tool cannot be expected to raise the number of right answers much, and the question becomes whether it can learn to find and cite the right provisions.

**Why a warm start comes before reinforcement learning.** In reinforcement learning (RL) a model tries a task many times and is pushed towards the attempts that earn a reward. It can only learn from attempts that earn something. On validation the untuned model stopped by itself in 22% of its attempts and mostly ran into the limit of eight rounds. Under a training loop that simply cuts off at the limit, most attempts would earn nothing. A *warm start* first shows the model complete, successful exchanges, tool calls included, and trains it to write the model's side of them. RL was run later; see [Look-up training: results on 358 questions](#look-up-training-results-on-358-questions).

**How the examples were made.** The untuned model attempted all 1,376 training questions once. An attempt was kept only if the answer was right, the model stopped by itself, no tool call failed or was repeated, and it had opened at least one provision the authority itself listed. That left 204 examples (163 Ja, 41 Nej). 191 were trained on for three passes and 13 held back.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/warm_start_dark.svg">
  <img src="results/figures/warm_start_light.svg" alt="Warm-started minus untuned on 58 validation questions, in percentage points with 95 percent ranges. Stopped by itself +35.1. Gave an answer line +8.0. Opened a listed provision +1.8. Cited recall +1.3. Cited precision −1.7. Right answer with tools +1.7. Right answer without tools −9.8. Only the first two and the last have ranges that leave out zero.">
</picture>

Validation, 58 questions, three samples per model (the "opened" and "cited" rows use the 56 questions for which the authority's list could be read):

| Measure | Untuned | Warm-started | Difference, 95% range |
|---|---|---|---|
| Stopped by itself | 21.8% | 56.9% | **+35.1** (+24.4 to +46.0) |
| Gave an answer line | 87.9% | 96.0% | **+8.0** (+2.9 to +13.5) |
| Opened a provision the authority listed | 68.5% | 70.2% | +1.8 (−5.4 to +9.0) |
| Cited recall: share of the listed provisions it cites | 55.1% | 56.4% | +1.3 (−2.0 to +4.9) |
| Cited precision: share of its citations that are listed | 44.6% | 42.9% | −1.7 (−6.6 to +3.5) |
| Right answer, with the tools | 43.7% | 45.4% | +1.7 (−6.9 to +10.7) |
| Right answer, no tools and no law | 61.5% | 51.7% | **−9.8** (−19.0 to −0.6) |

- It learned what the filter selected for: finish in time and give an answer. Nothing measurable changed in what it finds, cites or decides.
- It cost something. With no tools at all the warm-started model is about 10 points worse than before. This comparison was read after the run, not written down in advance, and the untuned samples come from an earlier session. In a repeat with fresh samples the loss was −6.9 points (range −16.7 to +1.6), so it is not established.
- With tools, both versions are below a coin flip. The untuned model does worse with the tools than with nothing (43.7% against 61.5% right: −17.8 points, range −28.8 to −6.4). An attempt that ends without an answer counts as wrong, but that is only 12% of the untuned attempts and does not explain the whole gap. In a repeat the gap was −11.5 points (range −24.2 to +1.7).
- The examples had a built-in limit. Only 40 of the 204 opened a listed provision that the question did not already name. The model's own attempts mostly show opening what it was told about, not finding what it was not.

**Pilot: examples written by a stronger model.** The limit above suggests taking the examples from a model that already finds provisions. As a pilot, six larger models were given the same prompt, tools and limit on 40 training questions (20 Ja, 20 Nej), one attempt each, and their attempts went through the same filter:

| On the same 40 training questions | Right | Stopped by itself | Kept by the filter | Kept, and opened a listed provision the question does not name |
|---|---|---|---|---|
| Qwen3.5 9B, untuned (its attempts from the run above) | 19 | 10 | 4 | 0 |
| GPT-6.1 Sol (closed) | 30 | 40 | 28 | 21 |
| Muse Glimmer 1.5 30B | 23 | 16 | 6 | 4 |
| Qwen4 35B-A3B | 21 | 33 | 12 | 7 |
| Gemma 4 31B | 20 | 40 | 11 | 5 |
| gpt-oss-120b | 18 | 11 | 4 | 0 |
| Qwen3.8 27B | 9 | 11 | 6 | 3 |

- Only the closed model is right clearly more often than a coin. On a half-Ja, half-Nej draw a coin gets 20, and reaches 26 or more about 4 times in 100. The five open-weights models score 9 to 23.
- Some open models still show the missing behaviour. Qwen4 and Gemma stop by themselves and open provisions the question does not name, so their kept attempts could teach finding. Their answers are right about as often as chance, so those examples cannot teach deciding.
- What this does not show. Forty questions and one attempt show gross behaviour and cost, not rates: a share on 40 carries about ±15 points. No model's settings were tuned; Qwen3.8 27B ran out of room in 26 of 40 attempts because it thinks at length by default, so its row says the set-up did not suit it. Later trainings used examples from open-weights teachers; see [below](#look-up-training-results-on-358-questions).

Records: `results/teacher-lookup-pilot-2026-12-24/`. The closed model's rows are not kept in the repository, for the reason given under "Shorter reasoning from a stronger model".

The measures and the reading rule were written down before the run. Two comparisons were added after it: warm-started against untuned with no tools, and untuned with tools against untuned with nothing. Attempt records and a summary: `results/lookup-2026-12-24/`.

<details>
<summary>More detail: the collection, the tools and the loop</summary>

- The collection is built from every main act and consolidated act of the tax ministry in Retsinformation's open data that carries its text, plus the 1922 state tax act (*statsskatteloven*), whose text comes from Danish Dynaword. It has 10,190 distinct section texts and holds 140 of the 147 provisions the authority lists on the validation questions ([`checks/lookup_corpus_check.json`](checks/lookup_corpus_check.json)). It was not chosen by what the decisions cite, and it holds statutes only, so no tool can return a decision.
- Known gaps: changes passed between two consolidations are not applied, the 1922 act is shown as originally passed, and laws from other ministries are not included.
- Search is BM25, a standard keyword ranking, on Danish word stems, five hits at a time.
- The first version of the loop had a fault. The model was not told it had only eight rounds, and most attempts ended without an answer. Now the prompt states the limit, and the model is told when it is reached. All figures above with the tools use the corrected loop, in the variant that asks the model to read at least one section (`lookup_must`).
- Citations are logged, not rewarded. The authority's list is broad, and in a published experiment a reward for citing real statutes rose from 0.54 to 0.93 while the score for correct law stood still ([arXiv 2611.15346](https://arxiv.org/abs/2611.15346), table 7).
- For RL, the run reported below used this repository's own loop. Separately, the same task is wrapped for the [verifiers](https://github.com/PrimeIntellect-ai/verifiers) library ([`vf_taskset.py`](danish_tax_rulings/vf_taskset.py)). It has only been smoke-tested, with 8 episodes on Linux. It ends an attempt at the turn limit instead of asking for a last answer, which must be made the same before results are compared.

</details>

## Look-up training: results on 358 questions

After the first warm start, the look-up training was repeated with more and better examples, then followed by reinforcement learning. This section reports every setting scored on the 358 questions and the checks made on them.

**The scoring set.** 358 questions the adapters below were not trained on: the 58 validation questions and 300 questions from the training file, kept out of all look-up training, 179 answered Ja and 179 Nej. One ruling often holds several questions, and 109 of the 358 share a ruling with a question that some adapter saw. The other 249 are reported beside the full set. The look-up loop now allows 10 rounds. Every figure is the mean of three sampling passes unless noted.

| Qwen3.5 9B | Right, 358 | Right, 249 | Answered | Says Ja | Ranking |
|---|---|---|---|---|---|
| Untuned, statute tools | 48.1% | 43.9% | 84% | 62% | 0.580 |
| Untuned, law handed over, no tools | 59.9% | 58.5% | 99% | 41% | 0.637 |
| Untuned, law handed over, thinking on (two sampling passes) | 58.1% | 55.2% | 96% | 58% | 0.627 |
| Tuned on 96 look-up examples | 56.9% | 52.9% | 100% | 71% | 0.607 |
| Tuned on 190, three trainings | 60.1%, 57.0%, 56.6% | 56.9%, 53.5%, 54.4% | 100% | 53% to 61% | 0.642, 0.601, 0.593 |
| Tuned on 292 (two sampling passes) | 58.7% | 55.4% | 100% | 58% | 0.611 |
| Tuned on 343 | 59.3% | 55.2% | 100% | 61% | 0.639 |
| Tuned on 420, two teachers | 55.9% | 52.7% | 100% | 58% | 0.584 |
| Tuned on 402, examples of at most 6 rounds | 57.7% | 54.5% | 100% | 62% | 0.609 |
| Tuned on 744, three trainings | 56.1%, 56.1%, 58.6% | 52.5%, 54.2%, 54.8% | 99%, 99%, 97% | 46% to 53% | 0.597, 0.595, 0.653 |
| After reinforcement learning, 12 updates | 53.1% | 53.4% | 94% | 39% | 0.604 |
| *Word counting (naive Bayes), no model* | *58.1%* | *53.8%* | | | *0.612* |

Every tuned model beats the untuned model with the same tools: +7.7 to +11.9 points on the 358, with every 95% range above zero ([`summary_358.txt`](checks/runs-2026-12-27/summary_358.txt)). Most of this gain is answering. The untuned model gives no answer in 16% of its attempts, nearly always (158 of 169) because it repeats itself until the 4,000-token limit cuts it off ([`missing_answers.txt`](checks/runs-2026-12-27/missing_answers.txt)). With a missing answer counted as half right, the mean gain of the eleven tuned models is +1.8 points (range −1.5 to +5.4) in place of +9.4, and no single model's range excludes zero. The tuned models with tools and the untuned model with the law handed over are different settings, so the comparison between those rows is of end points, not a controlled test.

*Ranking* is how well the share of Ja answers over three passes orders the questions: 0.5 is a coin, 1.0 is perfect. It does not depend on how often a model says Ja.

**Where the examples came from.** Each training example is one complete look-up exchange that ended in the agency's answer. They were written by open-weights teacher models: Qwen4 35B-A3B first, with DeepSeek V4.1 Flash added from the 420-example file on. The 744-example file adds 284 examples written by a closed model, GPT-6.1 Sol. A closed model's output was therefore used as training material for these three adapters. Its examples and the adapters are not in this repository and are not published.

**What training changed: stopping, answering and what the model reads.** On the 58 validation questions (these runs used the earlier loop with 8 rounds, and fresh untuned samples), the model trained on an open teacher's look-ups stopped by itself in 87% of its attempts, against 26% untuned. Its right answers were 56.3% against 48.3%: +8.0 points with a range from −3.6 to +20.3, not established on 58 questions. Records: `results/warm3-2026-12-25/`.

What the model reads can be compared with the provisions the agency itself lists as applied. For 250 of the 358 questions that list holds a provision the question does not name. The measures are the usual ones for search agents: a *hit* is an attempt that opened at least one such provision (the `ever_read_right_doc` of [2510.24126](https://arxiv.org/abs/2510.24126)), *coverage* is the share of them that were opened, and *precision* is the share of all opened provisions that the agency lists ([`finding_358.txt`](checks/runs-2026-12-27/finding_358.txt)).

| Qwen3.5 9B, statute tools, 250 questions | Hit | Coverage | Precision | Look-ups per attempt | Right when hit / when not |
|---|---|---|---|---|---|
| Untuned | 32.4% | 18.0% | 46.8% | 8.1 | 43.6% / 50.1% |
| Tuned on 96 | 50.7% | 29.6% | 46.5% | 7.5 | 53.4% / 60.0% |
| Tuned on 190, three trainings | 51.9%, 52.1%, 58.5% | 32.0%, 31.0%, 36.9% | 50.0%, 52.3%, 49.7% | 7.8, 7.2, 8.7 | 59.4% / 60.7% (training 1) |
| Tuned on 343 | 62.0% | 39.2% | 48.2% | 9.3 | 57.2% / 61.4% |
| Tuned on 402, examples of at most 6 rounds | 63.9% | 40.7% | 43.6% | 10.0 | 57.8% / 59.8% |
| Tuned on 744, three trainings | 54.8%, 56.9%, 56.8% | 33.7%, 36.9%, 35.1% | 54.1%, 47.2%, 52.5% | 5.6, 7.7, 7.0 | 54.3% / 59.9% (training 1) |
| After reinforcement learning | 58.9% | 38.8% | 34.5% | 11.1 | 51.1% / 52.9% |

- Hit rate and coverage rose with tuning; precision did not. The first step, to about 51%, came with fewer look-ups than the untuned model makes. The later steps came with more look-ups, and more look-ups alone raise a hit rate.
- A hit does not go with a right answer. In every row shown, attempts with a hit are right no more often than attempts without; in two settings left out of the table they are 0.3 points ahead. The model reads more of the listed law and does not decide better for it. This is a descriptive split, not a test of cause.
- Reinforcement learning raised the hit rate by searching more. Its reward had a term for opening listed provisions. Look-ups rose from 7.8 to 11.1 per attempt and precision fell from 50.0% to 34.5%.
- The list is broad. It holds every provision the agency names, so a hit shows the model looked in a relevant place, not that it found the deciding rule. A hit rate can also look strong where coverage is poor, which is why both are shown.

**Beside the teacher.** The examples came from Qwen4 35B-A3B, which attempted every training question once, under the earlier loop with 8 rounds allowed. 206 of the 250 questions above are among them, and none of those gave a training example to the 402-example model. The student had 10 rounds allowed.

| Same 206 questions | Hit, one attempt each | Coverage | Look-ups per attempt |
|---|---|---|---|
| Teacher, Qwen4 35B-A3B (8 rounds allowed) | 61.2% | 39.7% | 8.4 |
| Student, untuned | 29.6%, 35.9%, 27.2% | 16.6% | 8.1 |
| Student, tuned on 190 (training 1) | 51.0%, 48.5%, 48.5% | 30.4% | 7.8 |
| Student, tuned on 343 | 61.7%, 60.7%, 59.7% | 38.0% | 9.3 |
| Student, tuned on 402 | 62.6%, 60.2%, 65.0% | 39.9% | 9.9 |

The three figures per student row are its three single passes. First pass against the teacher, the 402-example student is +1.5 points (range −5.3 to +8.7). It makes about a fifth more look-ups and was allowed two more rounds: if its attempts that went past 8 rounds are counted as misses, its hit rate is 54.5%. At about the teacher's number of look-ups, the 190-example student is 10 points below it (range −18.4 to −2.4). So tuning brought the student's reading close to its teacher's rate, at a somewhat larger search budget; the comparison does not show them equal. The teacher's attempts are not in the repository.

**What it did not change.**

- The lean moved, the ranking did not. The untuned model says Ja in 41% of its answers, the 96-example model in 71%, the 744-example models in about half. Points won on Ja questions were lost on Nej questions. On the 358, the adapters rank the questions at 0.584 to 0.653, around the untuned model's 0.637 with the law in its prompt. On the 249, every one ranks lower (0.539 to 0.608 against 0.615).
- More examples and a stronger teacher did not help. An example is kept only if its answer matches the key. A better teacher may therefore give more examples, not better ones: every kept example is right whoever wrote it.
- The 190-example model's lead of 0.2 points over the untuned model with the law sat on questions from rulings seen in training. For 24 scoring questions, another question from the same ruling was among the 190 training examples. On those the tuned model is right on 76.4%, the untuned model with the law on 51.4%. On the other 334 it is 58.9% against 60.5%. This is 24 questions and one adapter, so read it as a hint.
- Thinking did not help. With its private reasoning switched on, the untuned model wrote a median of 6,371 tokens per question and scored 58.1% against 59.9% without.
- Reinforcement learning made the score worse. Twelve updates with a reward for the right answer and for opening listed provisions ([`train/rl.py`](train/rl.py)) took the 190-example model from 60.1% to 53.1%. Its share of Ja rose from 48% to 82% by the fourth update, then fell to 43%. On the 358 the fall is −7.0 points (range −11.7 to −2.4); on the 249 it is −3.5 (range −9.2 to +2.4), and answers given fell from 100% to 94%. With a missing answer counted as half right the fall on the 358 is −3.9 points (range −8.1 to +0.3), so worse deciding is not established. The model also runs into the round limit far more often, in 36% of its attempts against 3% before ([`rl_limit.txt`](checks/runs-2026-12-27/rl_limit.txt)). The training code leaves an attempt that ran into the limit out of the update, 6 to 170 of 512 per update. By their rewards about as many of these would have been pushed up as down ([`missing_answers.txt`](checks/runs-2026-12-27/missing_answers.txt)), so this explains little by itself. One run, no control with a shuffled reward, so the cause is not isolated. One known cause was ruled out: a question whose attempts all earn the same reward pushes the model nowhere, and in a published GRPO run on tool calling that was 78% of the questions (see below). Here it was 9% to 39% per update, and every update held 32 Ja and 32 Nej questions ([`rl_groups.txt`](checks/runs-2026-12-27/rl_groups.txt)). The attempts themselves were 48% to 62% right, mostly near a coin, so the reward had little to sharpen.

**Is the answer inside the model, unused?** A *probe* asks this without letting the model write. The untuned model read each prompt once, with facts and law. Its internal state was kept at three places and nine depths, and a small linear classifier was fitted on it with 1,411 labelled training questions from rulings that hold no scoring question. Layer and place were chosen on training questions only, and the reading rule was written down before the run.

| On the 358 scoring questions | Ranking | 95% range |
|---|---|---|
| Classifier on the model's state | 0.653 | 0.597 to 0.710 |
| The model's own sampled answers | 0.637 | 0.582 to 0.690 |
| Word counting | 0.612 | 0.554 to 0.672 |
| Same classifier on the mean token embedding (control) | 0.587 | 0.527 to 0.646 |
| Same classifier, shuffled labels (control) | 0.487 | 0.426 to 0.547 |

The classifier's lead over the model's own answers is +0.015, with a range from −0.045 to +0.080, and on the 249 it ranks lower (0.594 against 0.615): no hidden better judge was found. Combined with the model's votes it adds +0.035 (range +0.002 to +0.069), a small gain from a look that was not planned before the run. The state before the model has written a word already ranks as well as its answers after reasoning. Adding the model's votes to the word counter's ranking, with no GPU at all, gives 0.679. Fitted on a quarter of the labels the classifier ranks at 0.637, so for this kind of read-out more labels help slowly (an added look, not planned before the run).

**How this compares with published work.** Predicting an outcome from the facts is hard for models of this size elsewhere too. Llama 3.1 8B, few-shot, reaches 51.1% on Indian court outcomes from the facts alone and 67.1% with case text and statutes ([2508.00709](https://arxiv.org/abs/2508.00709), table 3). With 12,178 training cases, a small encoder trained as a classifier reaches 78.2% while a 7B model tuned to write reasoned answers falls to 51.8%, below its untuned 57.3% ([2406.04136](https://arxiv.org/abs/2406.04136), table 3). Supervised tuning and two reinforcement-learning methods on a 30B model did not improve on the base model overall on a benchmark of rule-based legal reasoning ([2604.04443](https://arxiv.org/abs/2604.04443)). That reading improves while answers do not is reported elsewhere too. On a German public-law exam benchmark, retrieval raised the recall of the cited norms nearly threefold for at most 4.1 points on the essay score ([2611.18981](https://arxiv.org/abs/2611.18981)). In a study of question answering over policy documents, a tuned retriever raised the rank of the right passage (MRR 0.64 to 0.73 and above) while answer accuracy went from 0.605 to 0.580 ([2603.24580](https://arxiv.org/abs/2603.24580), tables 1 and 2). A study of long search runs separates a *retrieval gap*, where the evidence never surfaced, from a *utilization gap*, where it surfaced and the answer was still wrong ([2608.01913](https://arxiv.org/abs/2608.01913)); the second is what the split above shows. Work that distils a search agent into a smaller model usually reports the student beside the teacher on the same questions with the number of search calls, as here ([2604.04651](https://arxiv.org/abs/2604.04651): 47.9% against 60.3%, with 1.89 against 3.02 calls). Outside law, a research note on single-turn tool calling with Ministral 3 3B and LoRA adapters found the same order as here: supervised tuning helped (62.0% to 72.4% on API-Bank, three runs), plain GRPO ended below the untuned model (58.3%, one run), and GRPO started from the tuned model did not beat it (70.9%). Runs of one method differed by up to 6 points ([Thapliyal, December 2026](https://yashdthapliyal.com/blog/ministral-toolrl.html); [code and report](https://github.com/YashDThapliyal/ministral-toolrl)).

**What this does and does not show.** It shows that training on kept look-up exchanges teaches procedure, what to read, and lean. It does not show that a 9B model cannot learn to decide these questions: training on the verdict alone ranks the questions somewhat better when four trainings are averaged, though new questions alone have not settled it ([next section](#three-further-tests-on-the-358-questions)), and a read-out that finds nothing more is not proof that nothing more is there.

Records: [`checks/runs-2026-12-27/`](checks/runs-2026-12-27/) holds the scripts and outputs of the tables above, the probe, the verdict-only read-out and the round-limit counts. The per-question answers behind the tables are not in the repository, nor are the records behind the 24-question split, the token count of the thinking run and the earlier-rulings test.

## Three further tests on the 358 questions

These ran on 29 December 2026, and four more verdict-only trainings on 30 December, without look-up tools and with the applied law in the prompt. What would be compared, and what would count as a gain, was fixed before the runs. Ranges are 95% ranges from redrawing whole rulings 2,000 times. The untuned model, asked again in the same session, is right on 59.1% (59.9% in the earlier run).

### Training on the verdict alone, repeated

The model was trained to write only `Svar: Ja` or `Svar: Nej`, with the settings of the [answer-only model](#teaching-a-small-model-the-task) above, apart from the number of passes. No ruling behind a scoring question was in the training data. One adapter saw 1,395 questions from 2015 to 2024 three times. The other saw 3,871 questions from 2006 to 2024 once; 1,995 of these had no law text. *Ranking* is read without sampling, by forcing the text `Svar:` and comparing how likely the model finds Ja and Nej.

| 358 scoring questions | Ranking | Minus untuned | Right | Says Ja |
|---|---|---|---|---|
| Untuned | 0.627 | | 58.1% | 20% |
| 1,395 questions, three passes | 0.670 | +0.043 (−0.024 to +0.112) | 58.1% | 78% |
| 3,871 questions, one pass | 0.684 | +0.057 (−0.010 to +0.125) | 62.3% | 27% |
| *Word counting, fitted on the 1,395 / the 3,871* | *0.612 / 0.643* | | | |

*Right* here is the forced answer, Ja where the model finds Ja more likely than Nej, not a written answer.

- By the rule fixed beforehand neither training is a gain. The rule asked for a range above zero. With 358 questions a true gain of this size would often be missed, so this does not show that there is none.
- More different questions did not measurably help: +0.014 for the larger set (range −0.041 to +0.071). The two sets also differ in years, in law text and in the number of passes.
- On the 220 older questions the two rank at 0.660 and 0.623, against 0.603 untuned. Both ranges include zero.
- The first adapter overfits. From the second pass to the third, its loss on the 58 validation questions rose from 0.153 to 0.247 while the training loss fell. After passes 1 and 2 it ranked the 358 at 0.693 and 0.699. These were reported, not chosen.
- The cut between Ja and Nej is unstable. Between the four versions the share of Ja runs from 27% to 94%, so right answers follow the ranking only loosely.

*Found after the scores were seen, so not a result:* the average of the four versions (the three passes and the larger set, each put on the same scale) ranks at 0.724, +0.098 over the untuned model (range +0.039 to +0.155), and at 0.702 on the 220 older questions (+0.099, range +0.023 to +0.176). It is the best of four combinations tried, and three of the four versions come from one training. The average of the two final adapters, also not named in the rule, ranks at 0.695 (+0.068, range +0.003 to +0.132) and is not above zero on the 220. Testing this needed new trainings with the average named in advance.

**Four new trainings, 30 December 2026.** Two recipes, two random seeds each: 1,395 questions for two passes, and 3,583 questions for one pass. The rule was written down before the run. The figure that counts is the average of all four read-outs, each put on the same scale within a question set, minus the untuned model, over three sets together. The third set is 256 questions from 2015 to 2024 that had never been scored. The gain would be called confirmed if the range was above zero both overall and on those 256, and repeated if it was above zero overall and the 256 only pointed the same way. The outcome is *repeated*.

| Ranking | 256 new | 358 | 220 older | All 834 |
|---|---|---|---|---|
| Untuned | 0.569 | 0.626 | 0.605 | 0.603 |
| 1,395 questions, seed 1 | 0.584 | 0.681 | 0.691 | 0.654 |
| 1,395 questions, seed 2 | 0.628 | 0.692 | 0.682 | 0.670 |
| 3,583 questions, seed 1 | 0.529 | 0.656 | 0.666 | 0.619 |
| 3,583 questions, seed 2 | 0.614 | 0.709 | 0.722 | 0.683 |
| **Average of the four** | **0.610** | **0.717** | **0.719** | **0.685** |
| Average minus untuned | +0.042 | +0.091 | +0.114 | +0.082 |
| 95% range | −0.058 to +0.145 | +0.022 to +0.156 | +0.036 to +0.194 | +0.032 to +0.130 |
| *Word counting, fitted on the 3,583* | *0.505* | *0.631* | *0.655* | |

- The averaging idea came from the 358 and the 220. For those sets this is a repeat with new trainings, not with new questions.
- The new set holds only 73 Nej questions, so a true gain of 0.07 could be missed there. Its gain is not shown to differ from that on the other two sets (+0.056 lower, range −0.061 to +0.166).
- No scoring question comes from a ruling in the training files, and the three sets are about equally close to the training questions in wording.
- One training says little. The larger recipe gained 0.017 with one seed and 0.080 with the other. The average is no better than the best single version (0.683); it removes the luck of one training.
- As answers the versions are unusable without a new cut-off: on the 358, where half the answers are Ja, they say Ja to 62% to 100%.

### Adding the authority's own material

The untuned model got the same prompts with more and more of the authority's own text. If it lacks material, handing the material over should help. A second run the same evening tested the first one's result and did not confirm it.

**First run**

| Added to facts and applied law | Questions | Right without | Right with | Difference |
|---|---|---|---|---|
| The agency's paragraphs on law and practice | 312 | 58.7% | 63.1% | +4.5 (+0.4 to +8.9) |
| Summaries of the earlier rulings the agency cites | 203 | 56.0% | 62.6% | +6.6 (+0.2 to +13.3) |
| The agency's full reasoning | 312 | 58.7% | 93.7% | +35.0 (+30.5 to +40.1) |

- By the rule fixed beforehand, the first two rows made missing material part of the cause. Both headings told the model that the authority refers to these texts, and no unrelated text was tried. The second run was made to close those two gaps.
- The paragraphs were picked by a word filter that drops anything about the case itself and also loses some law and practice. 46 of the 358 questions have no such paragraph, and 203 cite a ruling that is in the collection used here. At most five summaries were given, each cut at 1,500 characters.
- The full reasoning is an upper bound, not a score. Sentences that state the answer outright were removed, but the rest often gives the outcome in other words. The test cannot tell following an argument from reading off a conclusion.
- All of the gain is on Ja questions, and the model says Ja more often with more text. Read by ranking, which ignores that lean, both additions help when the answer is forced: 0.621 to 0.672 (+0.051, range +0.005 to +0.097) and 0.576 to 0.669 (+0.093, range +0.012 to +0.176). By the share of Ja in three written answers the rulings also help (+0.087, range +0.003 to +0.177), and for law and practice the range touches zero (+0.053, range −0.000 to +0.111).

**Second run: every cited text we could collect, and a search**

The collection was extended with guidance passages quoted in earlier rulings, the notes to 1,340 tax bills, and 83 of the 89 EU judgments cited. Four versions of the prompt were compared with the law alone, all under the same neutral heading, "Material from before the decision (not necessarily relevant)", and none with a text as new as the case.

| 358 questions, law in every prompt | Right | Right on Ja | Right on Nej | Says Ja | Ranking |
|---|---|---|---|---|---|
| Law only | 59.3% | 50.3% | 68.3% | 41.0% | 0.627 |
| + all cited texts we hold (287 questions have one) | 59.7% | 57.9% | 61.5% | 48.2% | 0.657 |
| + the cited rulings only (203 questions have one) | 59.8% | 58.7% | 60.9% | 48.8% | 0.672 |
| + what a keyword search finds | 58.3% | 67.4% | 49.2% | 59.2% | 0.640 |
| + the texts found for another question | 56.4% | 59.0% | 53.8% | 52.6% | 0.634 |

- Search is not shown to help: −1.0 points against the law alone (range −6.0 to +3.6) and +1.9 against unrelated text (range −2.2 to +5.8). On other questions the search had a cited ruling among its first five in half the cases, so a gain of about 2 points was expected, and 358 questions cannot show one that small.
- No gain is shown for the cited texts themselves either: +0.3 points on the 287 questions that have one (range −4.8 to +5.5). Guidance, bill notes and EU judgments add nothing measurable to the rulings (−3.5, range −9.1 to +2.2, 163 questions).
- The 6.6 points for cited rulings depended on the wording. The same summaries for the same 203 questions gave +1.8 under the neutral heading (range −4.2 to +8.3). Only the heading and the way each ruling is labelled changed, and the two versions differ by 4.4 points (range 0.2 to 8.5). The 4.5 points for law and practice were found under a heading of the same kind and have not been retested.
- What stayed is the ranking with cited rulings: 0.576 to 0.659 on the 203 (+0.084, range +0.012 to +0.157). It is the same questions and the same rulings, so it is not independent confirmation.
- Any added text makes the model say Ja more often, unrelated text included. Beyond that it seems to follow the outcome of the rulings it is shown: where those mostly answered Ja (72 questions) it went from 45% to 70% Ja, and where they mostly answered Nej (48 questions) from 44% to 40%. This split was made after the scores were seen.

### Danish models

[Danish Foundation Models](https://huggingface.co/danish-foundation-models) publishes two families: *Munin*, larger foreign base models trained further on Danish, and *Mimir*, small models of its own. They got the prompt used for Qwen3.5 9B, unchanged. Mimir works with 4,096 tokens, so all are compared on the 232 questions that fit with 1,024 tokens left for the answer. 128 of these are Nej, so always answering Nej would give 55.2%.

| 232 questions | Parameters | Right | Mean of Ja and Nej hit rates | Right, minus Qwen3.5 9B |
|---|---|---|---|---|
| Qwen3.5 9B, untuned | 9B | 61.5% | 60.4% (55.0 to 65.9) | |
| DFM-Mimir v1.8 | 1.8B | 58.2% | 58.1% (51.8 to 64.6) | −3.3 (−10.1 to +4.8) |
| Munin 1.0 on Ministral 3 8B | 8B | 57.8% | 58.1% (53.1 to 63.3) | −3.7 (−9.7 to +2.7) |
| Munin 1.0 on Qwen3.5 9B Base | 9B | 56.6% | 56.7% (51.6 to 61.4) | −4.9 (−10.2 to +0.6) |
| DFM-Mimir | 1.8B | 54.7% | 55.6% (49.2 to 62.5) | −6.8 (−14.3 to +1.2) |
| DFM-Mimir v1.8 Mini | 0.7B | 52.2% | 50.0% (43.8 to 55.8) | −9.3 (−17.4 to −1.8) |
| Munin 1.0 on Apertus 8B | 8B | 50.6% | 51.3% (47.0 to 55.5) | −10.9 (−18.0 to −4.0) |
| DFM-Mimir v1.5 | 1.8B | 47.8% | 50.4% (44.6 to 56.4) | −13.6 (−21.6 to −5.0) |

- None is above the untuned Qwen3.5 9B. Munin on Apertus and Mimir v1.5 are below it. Mini is below it as scored, but not when a missing answer counts as half right. For the other four the difference may be chance. That is not a finding of equality: 232 questions cannot show small differences.
- This is not a ranking of the models at their best. The prompt was written for the Qwen model and not fitted to the others. Qwen and Munin are means of three samples with up to 4,000 tokens; Mimir answered once with greedy decoding (always the likeliest next token) and up to 1,024 tokens, following its documentation.
- They fail differently. Munin on Apertus mostly answers in a word or two, without reasoning. Most missing answers of Munin on Qwen, and all of Mimir v1.8's, are repeated text cut at the limit. Mimir v1.5 says Ja in 75% of its answers, Mini in 27%.
- Made to answer at once, no Danish model is shown to order the questions better. The highest on 346 questions are 0.684 (Munin on Ministral) and 0.659 (Munin on Qwen), against 0.626 for Qwen3.5 9B. Both ranges for the difference include zero.
- DFM-Mimir v1.5 Micro (0.3B) is not scored on these questions: the session ended after 173 of its 232 answers.

<details>
<summary>Checks behind these runs</summary>

- The untuned model's read-out was compared with the stored one before anything else was read: 0.627 against 0.624 on the 358, and identical on the 220 older questions.
- Mimir reads the prompt in both directions, which a serving program can get wrong without an error. For each Mimir model served by vLLM, the scores of five possible first tokens on 20 prompts were compared with Transformers, run both the right way and the wrong way. They sat 0.03 to 0.04 from the right reading and 1.0 to 1.4 from the wrong one ([`mimir_parity.txt`](checks/runs-2026-12-29/mimir_parity.txt)).
- For the Munin models the server's prompt length matched the reference on all 358 questions. The likeliest first token came up a little less often than the reference predicts: by 4 points for Munin on Apertus, as for Qwen3.5 9B itself, and by 7 for the other two. The prediction uses only the five likeliest tokens, so it is somewhat too high. With the questions shuffled the gap is 14 to 45 points ([`munin_parity.txt`](checks/runs-2026-12-29/munin_parity.txt)).
- Model revisions are pinned in [`danish.sh`](checks/runs-2026-12-29/danish.sh).

</details>

Records: [`checks/runs-2026-12-29/`](checks/runs-2026-12-29/) holds the scripts and the scored output of all three tests. They read files that are not in the repository: the per-question answers, the adapters and the two verdict-only training files. The scripts that collected the larger question set are not in the repository yet either. The scripts and output of 30 December are in [`checks/runs-2026-12-30/`](checks/runs-2026-12-30/); the training scripts there also read files that are not in the repository. The answers of the six larger models are in [`results/test278-2026-12-30/`](results/test278-2026-12-30/).

## How larger models do

The first set in this repository is a pilot of 50 yes/no questions from 46 decisions: 20 from Skatterådet, 18 from appeal boards and 12 from the Parliamentary Ombudsman (Folketingets Ombudsmand). 25 answers are Ja and 25 Nej. Language models drafted and checked them. Seventeen models answered each question once on 17 December 2026.

![Share of the 50 pilot questions each model answered as the authority decided, with 95% intervals](results/v0-2026-12-17/scores.svg)

- The task is doable but not solved. The best three models got 45 of 50 right. The other API models got 32 to 42.
- It does not rank the models. With 50 questions, one score carries a range of about ±11 points. Of 136 model pairs, only three differences hold after correcting for the number of comparisons: each of the top three against the smallest model, DFM-Mimir-v1.5-Micro (311M parameters, 27 of 50).
- Several models lean towards Ja. Counting only the questions a model answered, the 16 API models were right on 87% of the Ja questions and 72% of the Nej questions.
- Some ran out of room. Seven models hit the 16,000-token limit without an answer on 2 to 11 questions.

On 30 December 2026 six larger models answered all 278 test questions, with the law in the prompt, one run each through OpenRouter with the providers' default settings and room for 16,000 tokens.

| Model | Balanced accuracy (95% range) | Ja questions right | Nej questions right |
|---|---|---|---|
| GPT-6.1 Sol | 79.8% (74.4 to 84.8) | 77% | 82% |
| Qwen4 35B-A3B | 66.8% (60.2 to 73.6) | 75% | 58% |
| DeepSeek V4 Pro | 66.6% (59.9 to 72.8) | 67% | 66% |
| Claude Sonnet 5.5 | 65.6% (59.1 to 71.8) | 63% | 68% |
| Gemma 4 31B | 63.0% (57.0 to 69.1) | 88% | 38% |
| *Word counting, no language model* | *59.8%* | | |
| gpt-oss-120b | 59.0% (52.3 to 65.5) | 65% | 53% |
| Qwen3.5 9B, untuned (mean of three runs) | 54.6% (48.8 to 60.2) | 51% | 58% |

- Against the untuned 9B model the gaps run from +25.2 points (GPT-6.1 Sol, range +18.9 to +31.7) to +4.4 (gpt-oss-120b, range −3.7 to +12.6). Only the last includes zero.
- These ranges are not corrected for six comparisons. With a correction, the range for Gemma 4 31B includes zero as well (−1.5 to +17.9).
- On balanced accuracy GPT-6.1 Sol is ahead of each of the other five, also after a correction for fifteen comparisons.
- On plain right answers, corrected the same way, GPT-6.1 Sol is above DeepSeek V4 Pro, Claude Sonnet 5.5 and gpt-oss-120b, and Gemma 4 31B is above gpt-oss-120b. GPT-6.1 Sol's lead over Qwen4 35B-A3B (p = 0.08) and Gemma (p = 0.90) may be chance there. Gemma answers Ja to 81% of the questions, and 72% of the answers are Ja, which helps it on that count.
- A missing answer line counts as wrong: nine for Qwen4 35B-A3B, three for DeepSeek V4 Pro.
- GPT-6.1 Sol may have read some of the rulings in training. It gets 18 of the 22 questions published after 15 September 2026 right, which gives no sign of that but is too few to rule it out.
- The prompt was written for the 9B model.

On 20 December 2026 larger models had answered 91 of the test questions, with and without the statute text. Right answers of 91, one sample each unless two are shown:

| Model | Facts only | Facts and law |
|---|---|---|
| GPT-6.1 Sol | 68 | 75 |
| Qwen4 35B-A3B | 48 (11 without an answer) | 63, 55 |
| Gemma 4 31B | 49 | 59, 57 |
| Claude Sonnet 5.5 | 48 | 57 |
| DeepSeek V4 Pro | 46 of 79 | 55 |
| gpt-oss-120b | not run with this prompt | 50 |
| *Word-count classifier* | | *58* |

After correcting for five comparisons, only Qwen4's gain from the law holds (p = 0.03), and that model's second sample was 8 questions lower. DeepSeek V4 Pro completed 79 of the 91 in both settings and got 46 right in each.

<details>
<summary>Notes on the pilot run and its checks</summary>

- Claude models drafted and checked the pilot, so Claude scores may be flattered. Some models may have seen some of the decisions in training; scores are not adjusted for that.
- GPT-6 Astra and GPT-6.1 Sol gave the same Ja or Nej on all 50 questions, so treat them as one data point.
- Mimir ran on one GPU with greedy decoding and a prompt not tuned for it, so its score says little about the model family.
- Key check: fresh models read each source decision and answered. One item (`fob_2025_9-1`) turned out to be badly worded; it was reworded, its key corrected by hand, and it has not been checked again. On the other 49 they agreed with the key every time.
- No-context check: fresh models that saw only the question got 27 of those 49, against 24.5 by chance. An earlier version with four answer options failed this check, because the correct option tended to be the most specific one, so every item was changed to yes/no.
- Planted leak: a sentence giving the answer away, added to 40 of the 50 items, was caught by the leak scan at 46 of 50 (p = 0.005). None of the 36 scans of the real pilot held after correction.
- Weak spot: 5 of the 12 Ombudsman items are access-to-documents cases, all answered Nej. A model that knows the topic could exploit that.

Raw answers are in `results/v0-2026-12-17/` and `results/auto-v1-*`, checks in `checks/`.

</details>

## How the questions are built

The tax questions are built by rule, with no model involved ([`tools/build_auto_items.mjs`](tools/build_auto_items.mjs)). Each one is a question an applicant put to Skatterådet, with the facts section as context and the council's own answer line as the key. A second tool adds the statute text the decision cites for that question ([`tools/add_law_text.mjs`](tools/add_law_text.mjs)). Qualified answers, and questions that depend on another question, are left out.

**Unseen decisions.** Every pilot and test decision was published on Retsinformation, the state's legal database, on or after 1 July 2025. That is after Danish Dynaword, a large open Danish training corpus, added its Retsinformation part (26 June 2025). 80 of the 278 test questions were decided earlier in 2025 and published there later. Binding rulings can appear on the tax agency's own site, skat.dk, before they reach Retsinformation, and when these 80 first became public was not checked. They are tagged, so they can be left out. Models trained after a decision was published may still have seen it, so each item stores its publication date and `score_models.mjs --after <date>` can filter on it.

**Test and training kept apart.** Training decisions stop at the end of 2023, validation is 2024, and the test set starts in February 2025. Questions close to a test question are removed from training.

<details>
<summary>More detail: filters, reviews and known defects</summary>

- Test set. Built in two steps: 198 questions decided after 1 July 2025, then 80 more from February to June 2025, added because 56 Nej questions were too few. 73 of the 205 decisions give two questions each.
- Reviews. Two fresh model sessions that had not seen how the test items were built found four kinds of defect in the law text. All were fixed by rule in the tool. What was left in place is listed in [`checks/test_notes_auto_skat_v4.json`](checks/test_notes_auto_skat_v4.json), for example 8 questions whose facts hint at the answer, and each question carries tags in [`checks/test_tags_auto_skat_v4.json`](checks/test_tags_auto_skat_v4.json).
- Training set. From 2,439 plain yes/no questions, 2,199 have statute text and 1,664 a usable reasoning text. After removing near-copies of test questions and repeats, 1,376 remain, from 998 decisions (`items/auto_skat_v6_sft_train.jsonl`). A smaller, balanced version has 802 (`items/auto_skat_v4_sft_train.jsonl`); no model trained on it has been scored.
- Reused wording. The agency repeats standard passages. The reasoning behind 31 test questions shares a fifth or more of its wording with one training text, counted against the 802-question file; those questions are tagged.
- Known leftovers. About a dozen training texts lean on the answer to another question in the same decision.
- Exclusions. Documents that mention dental care are left out. Drafting rules for the pilot: [ITEM_RULES.md](ITEM_RULES.md).

</details>

## What is borrowed and what is new here

| Part | Borrowed from | This repository's own |
|---|---|---|
| Leak scan | Multi-Legal-Bench ([2605.29738](https://arxiv.org/abs/2605.29738)) | applying it to Danish decisions, with a planted leak to test the scan itself |
| Shortcut baseline | the shortcut check in a UK Employment Tribunal study ([2607.04261](https://arxiv.org/abs/2607.04261)) | the classifier and its data split |
| Paired tests on the API runs | McNemar's exact test with Holm's correction, as in Multi-Legal-Bench | the scoring script, which redraws whole decisions for its ranges (a standard bootstrap) |
| Adapter and settings | LoRA ([2106.09685](https://arxiv.org/abs/2106.09685)); which layers and the learning rate after [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/); fixed number of passes after [2510.01624](https://arxiv.org/abs/2510.01624) | the code, written out on PyTorch |
| Answer-only control | label-only training in [2510.16686](https://arxiv.org/abs/2510.16686) and [2605.29076](https://arxiv.org/abs/2605.29076) | running it as the control for the reasoning on this task |
| Teacher texts | keeping only texts that reach the right answer, as in eXTC ([2605.29076](https://arxiv.org/abs/2605.29076)) | the Danish prompts |
| Look-up tools | search and read-by-id tools for legal search ([2510.24126](https://arxiv.org/abs/2510.24126)), and the wiki search environment in verifiers | the statute collection, law shown as of the decision date, provision matching (the ranking itself is standard BM25) |
| Read-out of the model's state | linear probes on hidden states ([1610.01644](https://arxiv.org/abs/1610.01644)) | the three places read, the bag-of-tokens control, and choosing layer and penalty on training questions only |
| RL update | the advantage and the clipped token weights follow prime-rl's defaults (not checked against its source) | the reward term for opening listed provisions, and the code, written out on PyTorch |
| Warm start before RL | Legal-R1 ([2610.18611](https://arxiv.org/abs/2610.18611)) and SynPlanResearch-R1 ([2603.07853](https://arxiv.org/abs/2603.07853)); training on a model's own filtered attempts is an established recipe | the rule that a listed provision must have been opened |

**Related benchmarks.** National law is covered for the US ([LegalBench](https://arxiv.org/abs/2308.11462)), China ([LawBench](https://arxiv.org/abs/2309.16289)), South Korea ([KBL](https://arxiv.org/abs/2410.08731)), Switzerland ([LEXam](https://arxiv.org/abs/2505.12864)) and Germany ([BenGER](https://arxiv.org/abs/2605.28183), [GPBam](https://arxiv.org/abs/2611.18981)), among others. We found no Danish benchmark that asks for the outcome of a case.

## Reproduce it

Scoring and data tools need Node.js 20 or later and nothing else. The look-up track needs Python 3.11 or later. Training and serving the 9B model needs a GPU; the runs here used one H100.

**Score a model on the pilot**

```bash
node tools/run_models.mjs --dry                                  # show the prompt, send nothing
node tools/run_models.mjs --models anthropic/claude-opus-5.5,openai/gpt-6.1-sol --run my-run
node tools/score_models.mjs results/my-run                       # accuracy, ranges, paired tests
node tools/plot_scores.mjs results/my-run                        # the pilot chart
```

Models run through Prime Intellect's inference API, or OpenRouter with `--provider openrouter`. The key is read from `PRIME_API_KEY` or `OPENROUTER_API_KEY`. Model IDs and cost are checked before anything is sent, and every raw answer is saved, failures included.

**Rerun the free checks and the charts from the files in this repository**

```bash
node tools/score_models.mjs results/v4-test-c-s1 --items items/auto_skat_v4_test_law.jsonl
node tools/shortcut_baseline.mjs --test items/auto_skat_v4_test_law.jsonl
node tools/leak_scan.mjs items/auto_skat_v4_test_law.jsonl --out my_leak_scan.json
node tools/plot_readme.mjs                                       # the README's model chart and the two training charts on this page
```

**Train an adapter and score it** (GPU)

```bash
# the exact scoring prompts, then the training rows
node tools/run_models.mjs --items items/auto_skat_v6_sft_train.jsonl --dump-prompts p2_train.jsonl
node tools/run_models.mjs --items items/auto_skat_v4_sft_val.jsonl --dump-prompts p2_val.jsonl
mkdir -p train/skat-sft-v6
node tools/export_sft_dataset.mjs items/auto_skat_v6_sft_train.jsonl p2_train.jsonl train/skat-sft-v6/train.jsonl
node tools/export_sft_dataset.mjs items/auto_skat_v4_sft_val.jsonl p2_val.jsonl train/skat-sft-v6/validation.jsonl

pip install -r train/requirements.txt -r train/requirements-gpu.txt
python train/sft.py --model Qwen/Qwen3.5-9B --train train/skat-sft-v6/train.jsonl \
    --val train/skat-sft-v6/validation.jsonl --out train/runs/my-run --weight-answers --answer-only \
    --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a
python train/merge.py --model Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
    --adapter train/runs/my-run/adapter-pass3.safetensors --out merged/my-run

vllm serve merged/my-run --served-model-name model --host 127.0.0.1 --port 8000 --language-model-only --max-model-len 20000
python train/generate.py --endpoint http://127.0.0.1:8000/v1 --model merged/my-run --name my-run --prompts p2_val.jsonl \
    --run my-val-s1 --temperature 0.7 --top-p 0.8 --top-k 20 --seed 1 --max-new-tokens 4000 --batch 128
node tools/score_models.mjs results/my-val-s1 --items items/auto_skat_v4_sft_val.jsonl
```

Leave out `--answer-only` to train on the reasoning first. A seed does not make a vLLM run repeat exactly, so expect samples to differ.

**Run the look-up track** (GPU for the model, any machine for the tools)

```bash
pip install -e ".[test]"
python -m pytest                                                 # tests, no model needed
node tools/fetch_acts.mjs                                        # statutes, one request per second
python -m danish_tax_rulings.build_corpus
python -m danish_tax_rulings.check_corpus items/auto_skat_v6_sft_train.jsonl items/auto_skat_v4_sft_val.jsonl

vllm serve Qwen/Qwen3.5-9B --served-model-name model --host 127.0.0.1 --port 8000 --language-model-only \
    --max-model-len 40000 --enable-auto-tool-choice --tool-call-parser qwen3_coder
python -m danish_tax_rulings.run --items items/auto_skat_v4_sft_val.jsonl --track lookup_must --model model \
    --base-url http://127.0.0.1:8000/v1 --out results/my-lookup/val-s1.jsonl --seed 1
```

`--track` can also be `closed` (no law), `rules` (the authority's provisions handed over), `paste` (one keyword search pasted in) or `lookup`. To make warm-start examples, run the track on the training questions and filter the attempts:

```bash
python -m danish_tax_rulings.exchanges --cap 2 --not-in items/auto_skat_v4_sft_val.jsonl \
    items/auto_skat_v6_sft_train.jsonl examples.jsonl results/my-lookup/train-s1.jsonl
```

Hold a few examples back as the `--val` file and train with `train/sft.py --weight-answers` as above. The paired differences and ranges in the look-up section come from the saved attempts:

```bash
R=results/lookup-2026-12-24
python tools/lookup_compare.py $R warm2-val-lookup_must-warm $R warm1-val-lookup_must    # with the tools
python tools/lookup_compare.py $R warm2-val-closed-warm $R lookup-val-closed             # no tools
python tools/lookup_compare.py $R lookup-train300-rules $R lookup-train300-closed        # law handed over or not
```

<details>
<summary>Rebuild the questions from the source decisions</summary>

```bash
node tools/harvest.mjs                    # 2025-2026 decisions and Ombudsman statements, about 1.5 h at 1 request/s
node tools/fetch_type.mjs AFG 2025-07-01  # Skatterådet binding answers
node tools/extract.mjs                    # XML to text
node tools/validate.mjs                   # check every pilot item against its source
```

The 802-question training set and the validation set, after harvesting 2015 to 2024 (`node tools/harvest.mjs --years 2024,...,2015 --types AFG`, several hours at 1 request/s):

```bash
T=items/auto_skat_v1_test.jsonl,items/auto_skat_v4_test_law.jsonl
node tools/build_auto_items.mjs --from 2015-01-01 --to 2025-02-03 --exclude items/pilot_v0.jsonl --out items/auto_skat_v4_train_all.jsonl
node tools/add_law_text.mjs items/auto_skat_v4_train_all.jsonl --out items/auto_skat_v4_train_law.jsonl
node tools/add_reasoning.mjs items/auto_skat_v4_train_law.jsonl --out items/auto_skat_v4_train_sft.jsonl --exclude-near $T
node tools/make_sft_split.mjs items/auto_skat_v4_train_sft.jsonl --test $T --val-from 2024-01-01 --out-prefix items/auto_skat_v4_sft
```

The raw XML and extracted text (about 710 MB) are not committed. `data/index.jsonl` holds the metadata of the harvested documents.

</details>

## Limits

- No Danish lawyer has reviewed the questions, the keys or the provision matching.
- Most models were trained once. The two verdict-only recipes of 30 December were trained twice and the 190- and 744-example recipes three times. For the last two, results span 3.4 points (before rounding) and 2.5 points, and one training's score on 358 questions carries a standard error of about 2.6 points.
- The 358 scoring questions hold 300 questions from the training years. 109 of the 358 share a ruling with a question some adapter was trained on, so the 249 without that overlap are reported beside them.
- 58 validation questions can show large changes in behaviour, not small changes in right answers.
- The read-out of the model's state is one simple classifier at three places in the prompt. Finding nothing more there does not show that nothing more is there.
- The key is what the authority decided. That is not always the only defensible answer.
- The look-up results are for one 9B model with three read-only search tools. They say little about tool use in general.
- The questions are public, so future models may be trained on them.

## Next steps

1. Review of the pilot questions by a Danish lawyer.
2. Fit a prompt for the Danish models on validation questions, and score the smallest one on the same questions.
3. More questions from new decisions each month, and a hidden test split.

The longer list, with the benchmarks each idea comes from: [ROADMAP.md](ROADMAP.md).
