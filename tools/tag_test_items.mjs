// Tag test items with properties a score should be reported by, without removing any item. Written before any
// trained model was scored, after an independent review (2026-12-21) found that test items are less independent of
// each other and of the training targets than a single accuracy figure suggests.
//
//   perDecision      how many test items come from the same decision (they share their facts)
//   decidedBeforeJuly2025  decided January-June 2025 and published on Retsinformation after 2025-07-01: outside the
//                    pilot's "decided after 1 July 2025" rule, inside its "published after the Dynaword cut-off" one
//   lawTruncated     the law text was cut at the cap of tools/add_law_text.mjs (--law-cap, default 24000)
//   redactedFacts    the facts contain three or more "[udeladt ...]" gaps left by the source's anonymisation
//   sharedReasoning  the largest share of one training or validation target's 8-word runs that also occur in the
//                    reasoning the tax agency wrote for THIS test question (runs that occur in either item's law text
//                    are not counted, so quoted statute does not inflate it). A high value means the test case was
//                    decided with the same standard wording as a training case: a different case on the same doctrine.
//                    null when no reasoning could be extracted for the test question.
//
// The test reasoning is never stored in the test file. Extract it to a scratch file first, and rerun this tool
// whenever the training set changes:
//   node tools/add_reasoning.mjs items/auto_skat_v4_test_law.jsonl --out <scratch>/test_reasoning.jsonl --raw
//   node tools/tag_test_items.mjs items/auto_skat_v4_test_law.jsonl --reasoning <scratch>/test_reasoning.jsonl \
//        --train items/auto_skat_v4_sft_train.jsonl,items/auto_skat_v4_sft_val.jsonl --out checks/test_tags_auto_skat_v4.json
import fs from 'node:fs';

const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const read = (f) => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const test = read(args[0]);
const reasoning = new Map(read(opt('--reasoning')).map((it) => [it.id, it.reasoning]));
const train = opt('--train').split(',').flatMap(read);
const OUT = opt('--out');
const CAP = Number(opt('--law-cap', 24000));

const runs = (s, n = 8) => {
  const w = s.toLowerCase().replace(/[^a-zæøå0-9§ ]+/g, ' ').split(/\s+/).filter(Boolean);
  const g = new Set();
  for (let i = 0; i + n <= w.length; i++) g.add(w.slice(i, i + n).join(' '));
  return g;
};
const targets = train.map((it) => ({ id: it.id, runs: runs(it.reasoning), law: runs(it.rules) }));
const perDecision = test.reduce((m, it) => m.set(it.source_eli, (m.get(it.source_eli) || 0) + 1), new Map());

const items = test.map((it) => {
  let shared = null, from = null;
  if (reasoning.has(it.id)) {
    const mine = runs(reasoning.get(it.id)), myLaw = runs(it.rules);
    shared = 0;
    for (const t of targets) {
      let n = 0, hit = 0;
      for (const g of t.runs) { if (t.law.has(g) || myLaw.has(g)) continue; n++; if (mine.has(g)) hit++; }
      if (n >= 30 && hit / n > shared) { shared = hit / n; from = t.id; }
    }
    shared = Math.round(shared * 100) / 100;
  }
  return { id: it.id, answer: it.options[it.answer], perDecision: perDecision.get(it.source_eli),
    decidedBeforeJuly2025: it.case_decided < '2025-07-01',
    lawTruncated: / …$/.test(it.rules) && it.rules.length >= CAP - 200, redactedFacts: (it.context.match(/\[udeladt/g) || []).length >= 3,
    sharedReasoning: shared, sharedReasoningWith: shared >= 0.2 ? from : null };
});
const count = (f) => items.filter(f).length;
const summary = { items: items.length, decisions: perDecision.size, twoPerDecision: count((x) => x.perDecision > 1),
  decidedBeforeJuly2025: count((x) => x.decidedBeforeJuly2025),
  lawTruncated: count((x) => x.lawTruncated), redactedFacts: count((x) => x.redactedFacts),
  noReasoningFound: count((x) => x.sharedReasoning === null),
  sharedReasoningAtLeast20: count((x) => x.sharedReasoning >= 0.2), sharedReasoningAtLeast40: count((x) => x.sharedReasoning >= 0.4) };
fs.writeFileSync(OUT, JSON.stringify({ test: args[0], train: opt('--train'), summary, items }, null, 1) + '\n');
console.log(JSON.stringify(summary));
