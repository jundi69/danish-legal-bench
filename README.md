# danish-legal-bench (pilot v0, unreviewed)

An open benchmark of Danish tax and administrative-law decisions: given the facts of a real, recent case and the rules the authority applied, does a model reach the authority's result?

**Status: pilot. 50 yes/no items, drafted and checked by language models, not yet reviewed by a lawyer. Do not cite scores from it.**

## Data

Source: Retsinformation's open data (ELI sitemap + per-document XML), which Civilstyrelsen licenses as "gratis, ikke-eksklusiv og ubegrænset brugsret" (copy, publish, alter, commercial use), see https://www.retsinformation.dk/static/api.html. Decisions are also free of copyright under ophavsretslovens § 9. Harvested at one request per second.

| items | source |
|---|---|
| 20 | Skatterådet binding answers (bindende svar) |
| 18 | Appeal boards: Ankestyrelsen 12, Udlændingenævnet 4, Arbejdsmiljøklagenævnet 2 |
| 12 | Folketingets Ombudsmand statements |

All tested decisions were made, and published, on or after 2025-07-01. Danish Dynaword's Retsinformation subset was added 2025-06-26, so these are unseen by Dynaword-trained models. Models with later training cutoffs should be scored only on items published after their cutoff (`published` field). Documents mentioning dental care are excluded. Answers are 25 Ja / 25 Nej.

## Checks run (pilot v0, 2026-12-15)

- `tools/validate.mjs`: schema, dates against Retsinformation metadata, evidence quotes verbatim in source, give-away words, max 2 items per document. All 50 pass.
All check figures below are one run each, by Claude Opus 5.5 subagents, on these 50 items.

- Key check (fresh models reading only each source decision re-derive the answer):
  - four-option version: 50/50 agreed;
  - final yes/no version: 49/50 agreed. The one disagreement, `fob_2025_9-1`, was flagged as ambiguous under the Ombudsman template (unlawful admission found, but no criticism word and no recommendation to reopen). It was reworded to ask about the finding itself, and its key (Nej) checked by hand against the source sentence "X Skole ikke under de foreliggende omstændigheder kunne optage din datter". The reworded item was not re-run through either check.
  - Borderline but kept: `retsinfo_2026_9670-1` (upheld with changed reasoning, keyed Nej), `retsinfo_2026_9648-1` and `retsinfo_2026_9481-1` (context leans toward the result without stating it).
- No-context check (a fresh model answers from question and options alone; chance is 50% on yes/no, 25% on four options):
  - four-option version: failed. Ombudsman 12/12 and appeals 13/18 right against chance 3 and 4.5, because the correct option was the most specific one. Converted to yes/no templates (`tools/to_yesno.mjs`).
  - first yes/no wording: 29/50.
  - final yes/no wording: 28/50 (Skatterådet 12/20, appeals 7/18, Ombudsman 9/12). Not distinguishable from chance overall at n=50, but the Ombudsman group was above chance in both yes/no runs (8/12, 9/12); with 12 items that is not conclusive, and it is the first thing to recheck when the set grows.

Outputs in `checks/`.

Both checks are model checks by the same model family that drafted the items. They are not expert review.

## Rebuild

```
node tools/harvest.mjs            # 2025-2026 retsinfo + fob documents, ~1.5 h at 1 req/s
node tools/fetch_type.mjs AFG 2025-07-01
node tools/extract.mjs
node tools/validate.mjs
```

Item rules: `ITEM_RULES.md`.
