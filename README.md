# Danish Legal Bench

Can a language model reach the same result as a Danish authority, given the facts of a real case and the rules it applied?

Danish Legal Bench tests this on recent Danish tax and administrative-law decisions: binding answers from Skatterådet, rulings from appeal boards such as Ankestyrelsen, and statements from Folketingets Ombudsmand. Every case is taken from Retsinformation's open data and was decided on or after 2025-07-01, after the cut-off of the largest open Danish training corpus.

**Status: pilot v0.** 50 yes/no items, drafted and checked by language models, not yet reviewed by a lawyer. A first scoring run of 17 models is [below](#first-results). Treat it as a method demonstration, not a leaderboard.

## Why

Danish language models are evaluated on general Danish ability. EuroEval, the main Danish benchmark suite, lists 35 Danish datasets and none of them is legal. The closest are the Danish citizenship tests, which ask about civic facts, not legal reasoning. Benchmarks of national law exist for the US (LegalBench), China (LawBench), South Korea (KBL), Switzerland (LEXam) and Germany (BenGER, GPBam). As far as we found, Danish law has none.

Danish decisions are a good source for one: Retsinformation publishes them as structured open data, the licence allows any reuse, and new decisions appear every week, so the benchmark can keep adding cases that no model has seen.

## Design

- **Open-book.** Each item gives the facts and, where the decision quotes them, the rules. It never gives the result or the reasoning that leads to it. The test is applying law to facts, not recalling it.
- **Unseen cases.** The tested decision is made and published on or after 2025-07-01. Danish Dynaword's Retsinformation subset was added on 2025-06-26, so Dynaword-trained models have not seen these cases. Every item stores its publication date, so a model with a later training cutoff is scored only on items published after it.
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

## Limits

- The items were drafted and checked by models from one family, which may later be scored on them. That is no substitute for review by a lawyer.
- 50 items is enough to test the method, not to rank models.
- "Unseen" is measured against Dynaword's cut-off. Retsinformation is public, so models trained after a decision's publication may have seen it.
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

The full list, with the benchmarks each idea comes from: [ROADMAP.md](ROADMAP.md).

## Rebuild from source

Needs Node.js 20 or later; no other dependencies.

```bash
node tools/harvest.mjs                    # 2025-2026 decisions and Ombudsman statements, about 1.5 h at 1 request/s
node tools/fetch_type.mjs AFG 2025-07-01  # Skatterådet binding answers
node tools/extract.mjs                    # XML to text
node tools/validate.mjs                   # check every item against its source
```

`data/index.jsonl` holds the metadata of every harvested document. The raw XML and extracted text (about 190 MB) are not committed; the commands above rebuild them.

## Licence

- **Code** (`tools/`): MIT, see [LICENSE](LICENSE).
- **Items, checks and results** (`items/`, `checks/`, `results/`): CC BY 4.0.
- **Source decisions:** Retsinformation's open data, which Civilstyrelsen licenses for free, non-exclusive and unrestricted use, including commercial use ([terms](https://www.retsinformation.dk/static/api.html)). Danish decisions are also free of copyright under ophavsretsloven § 9.

Not affiliated with Civilstyrelsen, Skatterådet, Ankestyrelsen, Folketingets Ombudsmand or any other authority.
