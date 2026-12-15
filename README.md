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
- Key check: a fresh model, reading only each source decision, re-derived the answer: 50/50 agreed (run on the four-option version; the yes/no keys follow mechanically from the same outcomes).
- No-context check: a fresh model answered from question and options alone. The four-option version failed (Ombudsman 12/12, appeals 13/18 right, chance 3 and 4.5), so those items were converted to yes/no templates; on the yes/no version it scored 29/50 (Skatterådet 12/20, appeals 9/18, Ombudsman 8/12; chance 25), within chance for n=50 (one-sided binomial p ≈ 0.16). Outputs in `checks/`.

Both checks are model checks by the same model family that drafted the items. They are not expert review.

## Rebuild

```
node tools/harvest.mjs            # 2025-2026 retsinfo + fob documents, ~1.5 h at 1 req/s
node tools/fetch_type.mjs AFG 2025-07-01
node tools/extract.mjs
node tools/validate.mjs
```

Item rules: `ITEM_RULES.md`.
