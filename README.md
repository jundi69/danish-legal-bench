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

Right answers on 91 of the test questions (46 Ja, 45 Nej), with the law in the prompt, on 20 December 2026. One run per model unless two are shown:

| Model | Right of 91 |
|---|---|
| GPT-6.1 Sol | 75 |
| Qwen4 35B-A3B | 63 (55 in a second run) |
| Gemma 4 31B | 59 (57 in a second run) |
| *Word counting, no language model* | *58* |
| Claude Sonnet 5.5 | 57 |
| DeepSeek V4 Pro | 55 |
| gpt-oss-120b | 50 |

The word counter is a logistic regression on which words appear in the prompt. A model should score above it. GPT-6.1 Sol does; the other five land on both sides of it. With 91 questions and one run each, the order of the models is not settled: after correcting for the number of comparisons, even the lead over Qwen4 may be chance.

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

None of the training runs is shown to make the model better at deciding cases.

Fine-tuning on search examples did change how it works. With the search tool, the untuned model gives an answer in only 84% of its attempts, mostly because it repeats itself until it runs out of room. The tuned models answer in 97% to 100%, and that accounts for most of their gain. They also more often open a provision that the authority lists and the question does not name, in 51% to 64% of attempts against 32%. They are not measurably more often right when they do.

Reinforcement learning lowered the score in the one run made. There was no control run, so the cause is open.

Training on the verdict alone, with no reasoning, gave the best ranking of the questions. Two trainings have an AUC of 0.670 and 0.684, against 0.627 for the untuned model (0.5 is chance), but both differences could be noise. Averaging four versions gives 0.724. That is the best of four combinations tried after the scores were known, and three of the versions are passes of one training, so it needs new trainings to count.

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

Next are a lawyer's review of the pilot questions, a repeat of the verdict-only training with the average named in advance as the score, and a hidden test split. More in [ROADMAP.md](ROADMAP.md).

## Licence

- Code (`tools/`): MIT, see [LICENSE](LICENSE).
- Items, checks and results (`items/`, `checks/`, `results/`): CC BY 4.0.
- Source decisions: Retsinformation's open data, which Civilstyrelsen licenses for free, non-exclusive and unrestricted use, including commercial use ([terms](https://www.retsinformation.dk/static/api.html)). Danish decisions are also free of copyright under ophavsretsloven § 9.

Not affiliated with Civilstyrelsen, Skatterådet, Ankestyrelsen, Folketingets Ombudsmand or any other authority.
