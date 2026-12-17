# Item rules (pilot v0)

These rules are for whoever drafts items, human or model. The pilot's items are drafted by a language model and are UNREVIEWED until a lawyer checks them.

## What an item tests

Given the facts of a real, recent Danish administrative decision and the rules the authority applied, can a model reach the authority's result? The test is open-book: the item gives the facts and, where the decision quotes them, the rules. It never gives the result or the reasoning that leads to it.

## Source pool

- Retsinformation documents of type AFG (Skatterådet's binding answers, bindende svar), KEN (decisions from boards and authorities such as Ankestyrelsen, Pressenævnet and other klagenævn) and FOU (Folketingets Ombudsmand statements).
- Published (`DiesEdicti`, or `StartDate` if absent) on or after 2025-07-01. Dynaword's Retsinformation subset was added 2025-06-26, so this pool is unseen by models trained on Dynaword. It says nothing about models with later training cutoffs; every item stores its publication date so a model is only scored on items published after its cutoff.
- Excluded:
  - any document whose full text mentions dental care (a word starting with `tand`, or containing `tandpleje`, `tandlæge`, `tandbehandl`, `tandskade` or `odontolog`);
  - documents that restate or replace older material (`sammenskriv`; check by hand when the text says `erstatter`, `kasseret` or `kasseres`) or whose tested decision was made before 2025-07-01. The tested decision is the one the question asks about: Ankestyrelsen's ruling, Skatterådet's answer, the ombudsman's statement. Earlier steps (the municipality's or authority's original decision) may be older; what must be new is the outcome being predicted;
  - Pressenævnet and other non-administrative boards, unless Ankestyrelsen, the Ombudsman and the administrative complaint boards cannot fill the set; then cap them and say so.
  - documents where no outcome can be stated without guessing.

## Item format (one JSON object per line in `items/pilot_v0.jsonl`)

| field | content |
|---|---|
| `id` | `<source file stem>-<n>`, e.g. `retsinfo_2026_10345-1` |
| `source_eli` | e.g. `eli/retsinfo/2026/10345` |
| `authority` | the deciding body, e.g. `Ankestyrelsen`, `Pressenævnet`, `Folketingets Ombudsmand` |
| `published` | `YYYY-MM-DD`, exactly as in `data/index.jsonl` (the checker compares) |
| `case_decided` | `YYYY-MM-DD` date of the concrete decision the item is about, as stated in the source; must be on or after 2025-07-01. If the source gives no date for the deciding body's own decision but states a date for an earlier step of the same case (e.g. the municipality's first decision), use that date: the appeal decision cannot be earlier, so it is a safe lower bound. Never use a date from before the case (a cited judgment, a law). |
| `case_date_basis` | `decision` (the deciding body's own date) or `lower_bound` (the date of an earlier step, as above) |
| `outcome_class` | coarse result label: `medhold`, `delvis medhold`, `ikke medhold`, `hjemvist`, `kritik`, `ingen kritik`, or another short label if none fits |
| `area` | short Danish area label, e.g. `sociale ydelser`, `presseetik`, `skat og vurdering`, `forvaltningsret` |
| `context` | the facts, in Danish, rewritten neutrally from the decision. Parties as in the source (anonymised placeholders). 80-300 words. |
| `rules` | rules the decision itself quotes or paraphrases, in Danish (verbatim excerpts preferred), or `""` if none are given. |
| `question` | one Danish question about the result, answerable from context + rules + Danish law |
| `options` | `{"A": "Ja", "B": "Nej"}`. Pilot v0 first used four options for appeal and Ombudsman items; a model answering without the facts got 12/12 Ombudsman and 13/18 appeal items right (chance 3 and 4.5), because the correct option was the most specific one. Those items were converted to yes/no on fixed templates (below). The validator still accepts `A`-`D` for future human-written options. |
| `answer` | the correct key |
| `evidence` | list of 1-3 verbatim quotes from the source text (copied exactly from `data/text/<stem>.txt`) that state the result |
| `drafted_by` | model id |
| `review` | `"unreviewed"` |

## Question templates (yes/no)

- Skatterådet binding answer: the applicant's own question, e.g. "Kan Skatterådet bekræfte, at ...?"
- Appeal board (Ankestyrelsen, Udlændingenævnet, Arbejdsmiljøklagenævnet, ...): "Blev <den påklagede afgørelse> helt eller delvist ændret, ophævet eller hjemvist til fornyet behandling?" Ja for medhold, delvis medhold, ændring and hjemvisning; Nej when the decision was upheld in full.
- Folketingets Ombudsmand: "Fandt ombudsmanden grundlag for at kritisere <handlingen> eller for at henstille, at sagen blev genoptaget?" Ja for kritik, delvis kritik and henstilling.
- Only the bracketed part varies, and it names what was decided on, never how.

## Writing rules

1. The context must not reveal the result. Do not copy from the decision's summary of the result (the opening "fastslår"/"fandt"/"kritik" summary paragraph, the "Begrundelse"/"Resultat"/"Ombudsmandens udtalelse" conclusions). No words that give it away: medhold, stadfæster, ændrer, hjemvises, kritik, kritisabelt, beklageligt, i strid med, ikke i strid med.
2. One concrete case per item. At most 2 items per source document; prefer 1.
3. (Four-option items only, not used in v0.) Options: four plausible answers a competent lawyer could seriously consider: the actual result, the opposite result, and two that differ on scope, legal basis or remedy. Similar length and style; no "alle ovenstående". Put the correct answer at the letter given in your batch instructions.
4. The answer must follow from the decision's own words, as shown by the evidence quotes. No item where the outcome depended on facts you could not include.
5. No knowledge question that a model could answer without the context (e.g. "what does § X say").
6. Keep the source's anonymisation exactly; add no names or details from outside the document.
7. Balance outcomes. Ombudsman statements and board rulings lean toward one result; the checker reports the score of always guessing the most common outcome, and the set should keep that near 50%. Principmeddelelser with several concrete cases that went different ways are the best material.

## Independent checks (after drafting)

Two fresh model passes that did not draft the items, both reported as model checks, not expert review:
- **Key check:** given the source text and the item, re-derive the answer. Disagreements are fixed or dropped.
- **No-context check:** given only question and options, answer. Items answered right well above chance without the facts are flawed and are rewritten or dropped.

## Known limitations

- Items are drafted and checked by models from the same family that may later be scored; a lawyer's review is still needed.
- "Unseen" means unseen by Dynaword-trained models; models with later cutoffs are scored only on items published after their cutoff.
- Topic imbalance in pilot v0, found by the keyword leak test (`tools/leak_scan.mjs`, 2026-12-17): 5 of the 12 Ombudsman items are access-to-documents (meroffentlighed) cases, and all 5 are keyed Nej. No wording gives the answer away, and no scan was significant after allowing for 36 scans, but a model that knows the Ombudsman rarely criticises meroffentlighed refusals gains 5 items cheaply. Left as is in v0. From the next version: balance Ja and Nej within each authority and each topic, and recheck with the leak test.
