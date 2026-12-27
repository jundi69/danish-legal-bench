# Roadmap

What to add next, and where each idea comes from. Ideas taken from other legal benchmarks name their source; ideas marked *ours* are new here.

## Done

- **Model-free keyword leak test** (adapted from Multi-Legal-Bench, Ovcharov 2026, arXiv 2605.29738). `tools/leak_scan.mjs` looks for answer words (ja, nej, indstilling) in what a model is shown, then trains a keyword classifier on all items but one and tests it on the one left out, with a permutation test for significance. Checked first on a planted leak: one sentence giving the answer away, added to 40 of the 50 items, was caught at 46/50 (p = 0.005). On pilot v0 (one run, 1,000 permutations), no test of 36 was significant after allowing for the number of tests; the lowest single p-value was 0.04, Ombudsman items with 20 keywords. Results: `checks/leak_scan_v0.json`.
  - **Finding:** 5 of the 12 Ombudsman items are access-to-documents (meroffentlighed) cases, and all 5 are Nej. That is a topic imbalance, not wording that gives the answer away, but a model that knows the Ombudsman rarely criticises such refusals gains from it. When the set grows, balance Ja and Nej within each topic.

- **First model scores** (2026-12-17, one run each, 17 models; paired statistics from Multi-Legal-Bench: McNemar's exact test with Holm correction). Results and caveats in the README, raw answers in `results/v0-2026-12-17/`.

- **A test set built by rule, and first trained models** (2026-12-20 to 12-23). 278 yes/no questions from 205 Skatterådet rulings, built with no model involved; own LoRA training code; an untuned, an answer-only and a reasoning-first Qwen3.5 9B scored in three samples. Results in the README.

- **Look-up track** (2026-12-24; tools after the multi-turn legal search work in arXiv 2510.24126, warm start after Legal-R1, arXiv 2610.18611). The model searches and reads the statutes itself. A first supervised warm start on the model's own filtered attempts taught it to finish, not to find. Results in the README, records in `results/lookup-2026-12-24/`.

## Next

1. **Repeat runs and DFM's larger Mimir models.** One run per model so far; repeat runs measure run-to-run variation. Mimir v1.5, v1.8, v1.8-Mini and the original Mimir are HrmTextForCausalLM checkpoints that need HRM-Text's runtime or DFM's patched llama.cpp. Planned as its own step (*ours*): score the whole Mimir family (the 1.8B models and the smaller ones) and DFM's Munin 1.0 models (the Danish post-trains of Qwen3.5-9B-Base, Apertus 8B and Ministral 3 8B; the Gemma 4 one if its gated files can be used; not the 120B Munin 2.0) on the 358 scoring questions and the test set, with the prompt fitted on validation questions first and three sampling passes each. The pilot ran Mimir v1.5 Micro once, with greedy decoding and a prompt not fitted to it, so that score says little about the family.
2. **Human baseline** (Vals Legal AI Report, which tested legal AI tools against a group of lawyers; BenGER, which timed human-written solutions). A law student or lawyer answers all items without the source decisions. Doubles as the expert review: every disagreement with the key is either a weak item or a wrong key.
3. **Expert partners** (LegalBench was built with legal professionals; LEXam with the Swiss Federal Supreme Court and universities). Candidates in Denmark: legal-AI researchers at the University of Copenhagen's law faculty, and its NLP group, which built LexGLUE and a Danish legal language model.

## When the set grows

4. **Which rule applies** (adapted from LegalScope, Wang et al. 2026, arXiv 2611.35671, which found models cite sources less well than they argue). Every decision cites the provisions it applied, so a second task, "name the decisive provision", gets its labels from the source. The provision must then be removed from what the model is shown. *First step done:* the look-up track withholds the provisions and logs which ones the model opens and cites; they are measured, not yet scored as a task.
5. **With and without the law** (KBL, Korea, which tests models with and without legal documents; GPBam, Germany, built around retrieval). Score each model with the quoted rules, without them, and with the full statute from Retsinformation, to separate knowing Danish law from applying what is handed over. *First runs done:* four larger models on 91 test questions, and the 9B model on 300 training questions; see the README.
6. **Reasoning types** (LegalBench's six types of legal reasoning; LawBench's memorise, understand, apply). Tag each item by what decides it, for example the facts, the reading of a rule, or procedure, so results show where models fail.
7. **Topic balance** (*ours*, from the leak test above). Balance Ja and Nej within each authority and each topic, and add a topic field to the item format.
8. **Hidden test split.** Keep part of each new version unpublished, so scores stay meaningful after the public items reach training data.
9. **Monthly growth** (*ours*). Re-run `tools/harvest.mjs`, which skips documents it already has, and draft items from the new decisions. About 1,400 decisions published since 2025-07-01 are already harvested; the pilot uses 46 of them.

## Later

10. **Free-text answers scored by checked judges** (LEXam, which validated its judge models against experts; Swiss-Bench SBP-002, Uenal 2026, arXiv 2603.23646, with a three-model judge panel checked against a human expert on 100 items). Tests the reasoning, not only the result. Needs expert-written answer guides.
11. **Seen against unseen** (*ours*, motivated by contamination studies that found law scores falling sharply when questions are reworded). Score models on decisions from before and after their training cutoff; a large gap suggests memorised cases rather than reasoning.
12. **Tax decisions from 2021 onwards.** Landsskatteretten and other tax decisions are not on Retsinformation; a reuse request (videreanvendelsesloven) to Skattestyrelsen and Skatteankestyrelsen is pending. Decisions from before 2025-07-01 would serve as training data and as the "seen" half of idea 11, not as unseen test items.
