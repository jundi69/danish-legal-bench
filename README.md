# Danish Legal Bench

Danish Legal Bench tests whether a language model reaches the same answer as Skatterådet, the Danish national tax council. It has 278 yes/no questions from published binding rulings of 2025 and 2026. A model gets the facts, the question and the statute text, and has to say whether the council answered Ja or Nej.

The repository also records a series of attempts to teach the task to a small open model, Qwen3.5 9B. It includes 1,376 training questions from 2015 to 2023, a search tool over 160 Danish laws (the texts are fetched by script), and LoRA and reinforcement-learning code written in plain PyTorch.

[Questions](items/auto_skat_v4_test_law.jsonl) | [Model results](#model-results) | [Usage](#usage) | [Fine-tuning](#fine-tuning-qwen35-9b) | [Full report](REPORT.md) | [Roadmap](ROADMAP.md)

Main findings:

* GPT-6.1 Sol gets 79.8% balanced accuracy (the mean of the hit rates on Ja and Nej questions), the untuned Qwen3.5 9B 54.6%. Always giving the same answer gets 50%, and a classifier that only counts words gets 59.8%.
* Fine-tuning on worked examples of looking up the law taught the 9B model to finish its answers. It is not shown to make the model better at deciding cases.
* Averaging four trainings on the verdict alone ranks the questions better than the untuned model: 0.685 against 0.603 over 834 questions, where 0.5 is chance. The averaging idea came from 578 of those questions. On the 256 new ones the gain may be chance.
* Reinforcement learning lowered the score in the one run made, with no control run.

No lawyer has reviewed the questions yet, so treat the scores as provisional.

## Example

In Denmark anyone can ask the tax authorities for a *bindende svar*, a binding ruling: "if I do this, will it be taxed?" Skatterådet decides the principled cases, and the rulings are published. Here a small waterworks asked two questions in the same case (from the validation set):

| Question | In English | Answer |
|---|---|---|
| Kan Skatterådet bekræfte, at der ikke opstår skattepligt i forbindelse med modtagelse af tilskud fra Landbrugsstyrelsen i forbindelse med skovrejsning? | Is the forest grant free of tax? | Ja |
| Kan Skatterådet bekræfte, at der ikke opstår skattepligt ved, at der er overskudsproduktion af el ved etablering af solcelleanlæg? | Is the surplus solar power free of tax? | Nej |

The corporation tax act exempts waterworks like this one, but a sentence in the same provision takes income from producing electricity out of the exemption. A model has to find that sentence and apply it.

## Model results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/models_dark.svg">
  <img src="results/figures/models_light.svg" alt="Balanced accuracy on the 278 test questions with 95 percent ranges. The same numbers are in the table below.">
</picture>

| Model | Balanced accuracy (95% range) | Ja questions right | Nej questions right |
|---|---|---|---|
| GPT-6.1 Sol | 79.8% (74.4 to 84.8) | 77% | 82% |
| Qwen4 35B-A3B | 66.8% (60.2 to 73.6) | 75% | 58% |
| DeepSeek V4 Pro | 66.6% (59.9 to 72.8) | 67% | 66% |
| Claude Sonnet 5.5 | 65.6% (59.1 to 71.8) | 63% | 68% |
| Gemma 4 31B | 63.0% (57.0 to 69.1) | 88% | 38% |
| *Word counting (logistic regression, no language model)* | *59.8%* | | |
| gpt-oss-120b | 59.0% (52.3 to 65.5) | 65% | 53% |
| Qwen3.5 9B, untuned (mean of three runs) | 54.6% (48.8 to 60.2) | 51% | 58% |

GPT-6.1 Sol is ahead of every other model on balanced accuracy. On plain right answers its lead over Qwen4 and Gemma is not established after correcting for fifteen comparisons. The order of the next four is not settled. The gap to the untuned 9B model has a range above zero for all but gpt-oss-120b, though Gemma's would not survive a correction for six comparisons.

* **Setup.** One run per model through OpenRouter on 30 December 2026, at the providers' default settings and with room for 16,000 tokens. The 9B model ran on a rented GPU a week earlier, with thinking off and at most 4,000 tokens. The prompt was written for the 9B model.
* **Scoring.** The last line `Svar: Ja` or `Svar: Nej` counts. A missing answer is wrong: nine for Qwen4 and three for DeepSeek. Balanced accuracy is used because 199 of the 278 answers are Ja.
* **Ranges** are 95% bootstrap ranges. They redraw whole rulings, because questions from one ruling share their facts.
* **Leaks.** The questions were scanned for words that give the answer away. The scan found none, though in 8 questions the facts hint at the answer ([list](checks/test_notes_auto_skat_v4.json)).

## Usage

Asking and scoring needs Node.js 20 or later and nothing else.

```bash
git clone https://github.com/jundi69/danish-legal-bench.git && cd danish-legal-bench

# show the first prompt, send nothing
node tools/run_models.mjs --items items/auto_skat_v4_test_law.jsonl --dry

# ask a model through OpenRouter (reads OPENROUTER_API_KEY), then score it
node tools/run_models.mjs --items items/auto_skat_v4_test_law.jsonl --provider openrouter --models openai/gpt-6.1-sol --run my-run
node tools/score_models.mjs results/my-run --items items/auto_skat_v4_test_law.jsonl
```

To rescore the stored answers of the six larger models, without a key:

```bash
node tools/score_models.mjs results/test278-2026-12-30 --items items/auto_skat_v4_test_law.jsonl
```

The model rows in the table come from [`models_278.py`](checks/runs-2026-12-30/models_278.py), whose random draws give ranges a few tenths apart from these.

Each line of the questions file is one question: the facts in `context`, the statute text in `rules`, the question in `question`, and the key in `outcome_class` as `ja` or `nej`. The [report](REPORT.md#reproduce-it) has the commands for training, serving, the search track and rebuilding the questions from the source decisions.

## Fine-tuning Qwen3.5 9B

Two early versions were scored on the test set. After that no trained version was scored on it. The versions in this table were compared on 358 other questions, half Ja and half Nej: the 58 validation questions and 300 taken out of the training file.

| Qwen3.5 9B | Right |
|---|---|
| Untuned, law in the prompt | 59.9% |
| *Word counting (naive Bayes; 55.3% if the cut is not set on these questions)* | *58.1%* |
| Untuned, searches the statutes itself | 48.1% |
| Fine-tuned on look-up examples, searches itself (eleven trained versions) | 55.9% to 60.1% |
| One of those, after reinforcement learning | 53.1% |

With the search tool, the untuned model answers in only 84% of its attempts and the tuned models in 97% to 100%. That accounts for most of the gain. On the 250 questions where the tax agency lists a provision that the question does not name, they open one in 51% to 64% of attempts, against 32% untuned. Attempts that open one are not measurably more often right.

None of the 358 questions was trained on, but 109 come from a ruling that also gave some version a training question. On the other 249 the fine-tuned models score 52.5% to 56.9%, against 58.5% untuned with the law. Of the seven look-up recipes, five were trained once and two three times.

### Training on the verdict alone

Here the model learns to write only Ja or Nej, with no reasoning. It is scored on ranking: how often a Ja question gets a higher score for Ja than a Nej question does (AUC, 0.5 is chance). In a first round the average of four versions looked best, but it was picked after the scores were known. So four new versions were trained, two recipes with two random seeds each, and their average was named beforehand as the figure that counts. None of the questions comes from a ruling in the training data. The 834 are the 358 above and 220 older ones, both already used in the first round, and 256 new ones.

| Questions | Untuned | Average of four | Gain (95% range) |
|---|---|---|---|
| All 834 | 0.603 | 0.685 | +0.082 (+0.032 to +0.130) |
| The 256 never scored before | 0.569 | 0.610 | +0.042 (−0.058 to +0.145) |

The new questions alone do not establish the gain. Single versions gained between 0.017 and 0.080 on all 834, and those two extremes are the same recipe with different random seeds. On the 358, where half the answers are Ja, the versions say Ja to 62% to 100%, so the scores need a new cut-off before they are usable as answers. The training files and the per-question scores are not in the repository.

### Other experiments

| Tried | Outcome |
|---|---|
| Seven models from Danish Foundation Models, 232 questions, prompt not adapted to them | 47.8% to 58.2% right, against 61.5% for the untuned Qwen model and 55.2% for always answering Nej; for four of the seven the gap may be chance |
| Adding summaries of the earlier rulings the tax agency cites, 203 questions | +6.6 points right (+0.2 to +13.3) when the heading said they were cited, +1.8 (−4.2 to +8.3) when it did not |
| Training on the verdict alone, first version | 56% balanced accuracy on the test set, against 53% to 58% untuned: no gain shown, and it says Ja more often |
| Training on the tax agency's reasoning, then the answer | 39% to 40% balanced accuracy on the test set, against 53% to 58% untuned; many answers never finish |
| Training on reasoning written by GPT-6.1 Sol | 61.4% right against 56.8% for answers only, on 220 older questions: a tie |
| Number of look-up examples, 96 to 744 | no trend in right answers |
| Thinking mode on, untuned | 58.1% right against 59.9% without |
| A search tool for earlier rulings | +4.5 points for one tuned model (+0.3 to +8.4), one run |
| Linear classifier on the untuned model's hidden states | ranks the questions about as well as the model's own answers |

[REPORT.md](REPORT.md) has the method and the ranges for each, and a 50-question pilot run on seventeen models. It also says, section by section, which records are in the repository.

## Repository structure

| Folder | Contents |
|---|---|
| [`items/`](items/) | the questions, in Danish |
| [`tools/`](tools/) | building, asking and scoring |
| [`train/`](train/) | LoRA, supervised training, reinforcement learning, generation |
| [`danish_tax_rulings/`](danish_tax_rulings/) | statute collection, search tools and the loop around them |
| [`results/`](results/), [`checks/`](checks/) | answers and scores for the test, pilot and validation runs; for later runs mostly summaries and scripts |

## Known limits

* The key is what the council decided. In some cases another answer can be defended.
* 278 questions are too few for small differences. In simulations with three samples per model, an 8-point gain was found in 97 of 100 comparisons at best, and about half the time when the two models' errors are unrelated. The larger models have one sample each.
* Any of the larger models may have seen some of the rulings in training. The questions are public, so later models may have been trained on them too. Each question carries its publication date.
* GPT-6.1 Sol wrote some of the look-up examples and training reasoning. The reasoning texts were removed from the repository on 25 December 2026. The look-up examples used for training, and the models trained on either, are not published.

## Citation

```bibtex
@misc{loose2026danishlegalbench,
  author = {Mikkel Loose},
  title  = {Danish Legal Bench},
  year   = {2026},
  url    = {https://github.com/jundi69/danish-legal-bench}
}
```

## Licence

Code (`tools/`) is MIT, see [LICENSE](LICENSE). Items, checks and results (`items/`, `checks/`, `results/`) are CC BY 4.0. The source decisions are Retsinformation's open data, which Civilstyrelsen licenses for free, non-exclusive and unrestricted use, including commercial use ([terms](https://www.retsinformation.dk/static/api.html)). Danish decisions are also free of copyright under ophavsretsloven § 9.

Not affiliated with Civilstyrelsen, Skatterådet, Ankestyrelsen, Folketingets Ombudsmand or any other authority.
