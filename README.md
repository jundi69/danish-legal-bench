# Danish Legal Bench

Yes/no questions from real Danish tax rulings, and a record of trying to teach a 9B model to answer them.

In Denmark anyone can ask the tax authorities for a *bindende svar*, a binding ruling: "if I do this, will it be taxed?" The national tax council, Skatterådet, decides the principled cases, and the rulings are published. Each question in the main set was put to the council by an applicant. A model gets the facts, the question and usually the statute text, and has to say whether the council answered Ja or Nej.

Two questions from the same case, a small waterworks (from the validation set):

| Question | In English | Answer |
|---|---|---|
| Kan Skatterådet bekræfte, at der ikke opstår skattepligt i forbindelse med modtagelse af tilskud fra Landbrugsstyrelsen i forbindelse med skovrejsning? | Is the forest grant free of tax? | Ja |
| Kan Skatterådet bekræfte, at der ikke opstår skattepligt ved, at der er overskudsproduktion af el ved etablering af solcelleanlæg? | Is the surplus solar power free of tax? | Nej |

The corporation tax act exempts waterworks like this one, but a sentence in the same provision takes income from producing electricity out of the exemption. A model has to find that sentence and apply it.

The repository contains 278 test questions from 2025 and 2026, 1,376 training questions from 2015 to 2023, the scripts that build and score them, a search tool over 160 Danish laws, and LoRA and reinforcement-learning code written in plain PyTorch.

No lawyer has reviewed the questions yet, so treat the scores as provisional.

## Results

### Larger models

All 278 test questions with the law in the prompt, one run per model through OpenRouter on 30 December 2026. The 9B model ran on a rented GPU a week earlier. Always answering Ja gives a balanced accuracy of 50%.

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

The word counter is a logistic regression on which words appear in the prompt. On balanced accuracy GPT-6.1 Sol is ahead of every other model; on plain right answers its lead over Qwen4 and Gemma may be chance. The order of the next four is not settled. The gap to the untuned 9B model has a range above zero for all but gpt-oss-120b, though Gemma's would not survive a correction for six comparisons. Any of these models may have seen some of the rulings in training.

### Training Qwen3.5 9B

Many versions had to be compared here, so the test set was left alone and these scores come from 358 other questions, half Ja and half Nej: the 58 validation questions and 300 taken out of the training file. None of them was trained on, but 109 come from a ruling that also gave some adapter a training question. On the other 249 the fine-tuned models score 52.5% to 56.9%, against 58.5% untuned with the law. The law is in the prompt unless the row says the model searches for it.

| Qwen3.5 9B | Right |
|---|---|
| *Word counting (naive Bayes here)* | *58.1%* |
| Untuned | 59.9% |
| Untuned, plus the rulings, guidance, bill notes and EU judgments the authority cites (287 questions have one) | 59.7% (59.3% without them, same session) |
| Untuned, searches the statutes itself | 48.1% |
| Fine-tuned on search examples, searches itself (eleven adapters) | 55.9% to 60.1% |
| One of those, after reinforcement learning | 53.1% |

None of the search trainings is shown to make the model better at deciding cases. Training on the verdict alone may improve the ranking somewhat ([below](#training-on-the-verdict-alone)).

Fine-tuning on search examples did change how it works. With the search tool, the untuned model gives an answer in only 84% of its attempts, mostly because it repeats itself until it runs out of room. The tuned models answer in 97% to 100%, and that accounts for most of their gain. They also more often open a provision that the authority lists and the question does not name, in 51% to 64% of attempts against 32%. They are not measurably more often right when they do.

Reinforcement learning lowered the score in the one run made. There was no control run, so the cause is open.

### Training on the verdict alone

Here the model learns to write only Ja or Nej, with no reasoning. It is scored on ranking: how often a Ja question gets a higher score for Ja than a Nej question does (AUC, 0.5 is chance).

On 29 December the average of four trained versions looked best, but it was picked after the scores were known. On 30 December four new versions were trained, and their average was named beforehand as the figure that counts. None of the questions comes from a ruling in the training data.

| Questions | Untuned | Average of four | Gain (95% range) |
|---|---|---|---|
| All 834 | 0.603 | 0.685 | +0.082 (+0.032 to +0.130) |
| 578 already used on 29 December (the 358 above and 220 older ones) | 0.618 | 0.718 | +0.100 (no range computed for the two together) |
| 256 never scored before | 0.569 | 0.610 | +0.042 (−0.058 to +0.145) |

The gain came back with new trainings, but the new questions alone do not establish it. Single versions gained between 0.017 and 0.080 on all 834, and those two extremes are the same recipe with different random seeds. On the new questions they ran from −0.040 to +0.059. The average is no better than the best single version (0.683); it removes the luck of one training. On the 358, where half the answers are Ja, the versions say Ja to 62% to 100%, so the scores need a new cut-off before they are usable as answers.

### Danish models

Three Munin and four Mimir models from Danish Foundation Models were tested on the 232 questions all of them have room for. They got 47.8% to 58.2%, against 61.5% for the untuned Qwen model and 55.2% for always answering Nej. For four of the seven the gap to Qwen may be chance. The prompt was written for Qwen and not adapted to them.

### Adding earlier rulings to the prompt

On 29 December, adding summaries of the earlier rulings the authority cites raised the untuned model by 6.6 points on 203 questions (95% range +0.2 to +13.3). The heading above them said that the authority refers to them. The same summaries were run again that evening under a neutral heading, "Material from before the decision (not necessarily relevant)", and the gain was 1.8 points (−4.2 to +8.3).

Unrelated texts under the neutral heading moved the model too: it said Ja in 53% of its answers instead of 41%. A change in right answers therefore has to be read next to how often the model says Ja.

### Other things tried

| Varied | Outcome |
|---|---|
| Training on the authority's reasoning, then the answer | 39% to 40% balanced accuracy on the test set, against 53% to 58% untuned; many answers never finish |
| Training on a stronger model's reasoning | 61.4% against 56.8% for answers only, on 220 older questions: a tie |
| Number of search examples, 96 to 744 | no trend in right answers |
| Two recipes, three trainings each | results 2.5 and 3.4 points apart |
| Thinking mode on | 58.1% against 59.9% without |
| A search tool for earlier rulings | +4.5 points for one tuned model (+0.3 to +8.4), one run |
| Linear classifier on the untuned model's hidden states | ranks the questions about as well as the model's own answers |

[REPORT.md](REPORT.md) covers each of these with the method and the ranges, along with a 50-question pilot run on seventeen models. It also says which records are in the repository and which are not.

## Scoring

- The last line `Svar: Ja` or `Svar: Nej` counts. A missing answer is wrong.
- 199 of the 278 test questions are Ja, so always saying Ja gets 72%. Scores on the full test set are therefore balanced accuracy, the mean of the hit rates on Ja and Nej, where always saying Ja gets 50%. The word counter gets 59.8%.
- Ranges are 95% bootstrap ranges. They redraw whole rulings, because questions from one ruling share their facts.
- The test questions were scanned for words that give the answer away. The scan found no leak, though in 8 questions the facts hint at the answer ([list](checks/test_notes_auto_skat_v4.json)).
- 278 questions are too few for small differences. In simulations with three samples per model, an 8-point gain was found about half the time when the two models' errors are unrelated.

## Use it

The questions are in [`items/auto_skat_v4_test_law.jsonl`](items/auto_skat_v4_test_law.jsonl): facts in `context`, statute text in `rules`, the key in `outcome_class`. Asking and scoring needs Node.js 20 or later and nothing else.

```bash
# show the first prompt, send nothing
node tools/run_models.mjs --items items/auto_skat_v4_test_law.jsonl --dry

# ask a model through OpenRouter (reads OPENROUTER_API_KEY), then score it
node tools/run_models.mjs --items items/auto_skat_v4_test_law.jsonl --provider openrouter --models openai/gpt-6.1-sol --run my-run
node tools/score_models.mjs results/my-run --items items/auto_skat_v4_test_law.jsonl
```

The [report](REPORT.md#reproduce-it) has the commands for training, serving, the search track and rebuilding the questions from the source decisions.

| Folder | Contents |
|---|---|
| [`items/`](items/) | the questions, in Danish |
| [`tools/`](tools/) | building, asking and scoring |
| [`train/`](train/) | LoRA, supervised training, reinforcement learning, generation |
| [`danish_tax_rulings/`](danish_tax_rulings/) | statute collection, search tools and the loop around them |
| [`results/`](results/), [`checks/`](checks/) | answers and scores for most runs, leak scans, session scripts |

## Limits

- The key is what the authority decided. In some cases another answer can be defended.
- The questions are public, so later models may have been trained on them. Each one carries its publication date.
- Most models were trained once.
- GPT-6.1 Sol wrote some of the training examples. Those examples, and the adapters trained on them, are not published.

Next are a lawyer's review of the pilot questions and a hidden test split. More in [ROADMAP.md](ROADMAP.md).

## Licence

- Code (`tools/`): MIT, see [LICENSE](LICENSE).
- Items, checks and results (`items/`, `checks/`, `results/`): CC BY 4.0.
- Source decisions: Retsinformation's open data, which Civilstyrelsen licenses for free, non-exclusive and unrestricted use, including commercial use ([terms](https://www.retsinformation.dk/static/api.html)). Danish decisions are also free of copyright under ophavsretsloven § 9.

Not affiliated with Civilstyrelsen, Skatterådet, Ankestyrelsen, Folketingets Ombudsmand or any other authority.
