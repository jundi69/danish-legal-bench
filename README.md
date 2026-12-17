# Danish Legal Bench

Can a language model reach the same result as a Danish authority, given the facts of a real case and the rules it applied?

Danish Legal Bench tests this on recent Danish tax and administrative-law decisions: binding answers from Skatterådet, rulings from appeal boards such as Ankestyrelsen, and statements from Folketingets Ombudsmand. Every case is taken from Retsinformation's open data and was decided on or after 2025-07-01, after the cut-off of the largest open Danish training corpus.

**Status: pilot v0.** 50 yes/no items, drafted and checked by language models, not yet reviewed by a lawyer. No model has been scored yet. Treat it as a method demonstration, not a leaderboard.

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

## Limits

- The items were drafted and checked by models from one family, which may later be scored on them. That is no substitute for review by a lawyer.
- 50 items is enough to test the method, not to rank models.
- "Unseen" is measured against Dynaword's cut-off. Retsinformation is public, so models trained after a decision's publication may have seen it.
- The items are public. Later versions will keep part of the set hidden, so scores stay meaningful once the public items reach training data.

## Scoring models

Models are asked through OpenRouter with one fixed Danish prompt (see `--dry`) and must end with "Svar: Ja" or "Svar: Nej". Every raw answer is saved, failures included. An unparsed answer or an error counts as wrong.

```bash
node tools/run_models.mjs --dry                                     # show the prompt and the token estimate
node tools/run_models.mjs --models anthropic/claude-opus-5.5,openai/gpt-6.2-sol --run v0-2026-12-17
node tools/score_models.mjs results/v0-2026-12-17                   # accuracy, 95% intervals, paired tests
```

The key is read from `OPENROUTER_API_KEY` or `~/.config/danish-legal-bench/openrouter.key`. `score_models.mjs --after <date>` keeps only items published after a model's training cutoff.

## Next steps

1. Review of all 50 items by a Danish lawyer.
2. Score a first set of models, open and closed, Danish and general.
3. Grow the set with each month's new decisions, and add a hidden test split.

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
