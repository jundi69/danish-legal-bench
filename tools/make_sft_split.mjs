// Turn supervised training items (from tools/add_reasoning.mjs) into a training and a validation file.
//
//   1. Drop items whose facts overlap a test item's facts: 30% or more of either item's 5-word runs appear in the
//      other. This catches a series on the same issue that the question filter misses (e.g. a training
//      decision on the same mink-compensation case as a test item).
//   2. Group near-identical items from different decisions (question word Jaccard >= 0.75, or 50%+ shared 5-word runs
//      in the facts) and keep one per group, so a series of decisions on one issue counts once; then at most 3 items per decision.
//   3. Items decided on or after the earliest test decision are dropped, so training always ends before the test
//      period starts. Of the rest, decisions made on or after --val-from become the validation set.
//   4. Within each decision year, Ja items are sampled down to the number of Nej items (seeded), because the source
//      is two-thirds Ja and the base model already says Ja too often. With --keep-all-train the training file keeps
//      every Ja item instead (for a run that corrects the skew another way, e.g. train/sft.py --weight-answers);
//      the validation file is the same either way.
//
// --keep-first a.jsonl,b.jsonl extends an earlier split after the pool has grown. The rows of those files are taken
// as they are in those files (not from the pool) and come first in step 2 (a series keeps its first item) and in the
// cap of 3 per decision, so every one of them stays and new items are added only where they do not repeat one. The
// run stops with an error if any of them would be dropped. It needs --keep-all-train, since balancing would drop
// earlier Ja rows. Use the earlier training and validation files; the validation file such a run writes is not the
// earlier one and is not used.
//
//   node tools/make_sft_split.mjs items/auto_skat_v4_train_sft.jsonl --test items/auto_skat_v1_test.jsonl,items/auto_skat_v4_test_law.jsonl \
//        [--val-from 2024-07-01] [--seed 20261220] [--out-prefix items/auto_skat_v4_sft] [--keep-all-train] [--keep-first items/a.jsonl,items/b.jsonl]
import fs from 'node:fs';
import { jaccard, runs5, words } from './common.mjs';

const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const VALUED = new Set(['--test', '--val-from', '--seed', '--out-prefix', '--keep-first']);
const IN = args.find((a, i) => !a.startsWith('--') && !VALUED.has(args[i - 1]));
const TEST = opt('--test', 'items/auto_skat_v1_test.jsonl');
const VAL_FROM = opt('--val-from', '2024-07-01');
const PREFIX = opt('--out-prefix', 'items/auto_skat_v4_sft');
const KEEP_ALL = args.includes('--keep-all-train');
const KEEP_FIRST = opt('--keep-first', '');
let seed = Number(opt('--seed', 20261220));
const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const shuffle = (a) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const read = (f) => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));

const key = (it) => it.options[it.answer];

const stats = {};
const firstItems = KEEP_FIRST ? KEEP_FIRST.split(',').flatMap(read) : [];
if (firstItems.length && !KEEP_ALL) { console.error('--keep-first needs --keep-all-train: balancing would drop earlier rows'); process.exit(1); }
const first = new Set(firstItems.map((it) => it.id));
const isFirst = (it) => first.has(it.id);
let items = [...firstItems, ...read(IN).filter((it) => !isFirst(it))].map((it) => ({ ...it, _r: runs5(it.context), _w: words(it.question) }));
stats.in = items.length;

const testItems = TEST.split(',').flatMap(read); // --test takes a comma-separated list
const testStart = testItems.map((it) => it.case_decided).sort()[0];
items = items.filter((it) => it.case_decided < testStart);
stats.testStart = testStart; stats.beforeTestStart = items.length;
// Sets of runs, indexed by run, so one pass over a set counts what it shares with every other. `some` asks whether any
// of them passes `test(its number, share of the given set found in it, share of it found in the given set)`.
function runIndex() {
  const holders = new Map(), sizes = [];
  return {
    add(runs) { for (const x of runs) { const h = holders.get(x); if (h) h.push(sizes.length); else holders.set(x, [sizes.length]); } sizes.push(runs.size); },
    some(runs, test) {
      const n = new Map();
      for (const x of runs) for (const i of holders.get(x) || []) n.set(i, (n.get(i) || 0) + 1);
      return [...n].some(([i, c]) => test(i, c / runs.size, c / sizes[i]));
    },
  };
}
const testRuns = runIndex();
for (const it of testItems) testRuns.add(runs5(it.context));
items = items.filter((it) => !testRuns.some(it._r, (_, a, b) => a >= 0.3 || b >= 0.3));
stats.afterTestOverlap = items.length;

const reps = [], repRuns = runIndex();
items = items.filter((it) => {
  if (reps.some((r) => r.source_eli !== it.source_eli && jaccard(r._w, it._w) >= 0.75)
    || repRuns.some(it._r, (i, a, b) => reps[i].source_eli !== it.source_eli && (a >= 0.5 || b >= 0.5))) return false;
  reps.push(it); repRuns.add(it._r); return true;
});
stats.afterSeries = items.length;

const perDoc = {};
items = [...items.filter(isFirst), ...shuffle(items.filter((it) => !isFirst(it)))].filter((it) => (perDoc[it.source_eli] = (perDoc[it.source_eli] || 0) + 1) <= 3);
stats.afterPerDecisionCap = items.length;
const lost = firstItems.filter((it) => !items.some((x) => x.id === it.id)).map((it) => it.id);
if (lost.length) { console.error(`--keep-first: ${lost.length} earlier rows would be dropped: ${lost.slice(0, 10).join(' ')}`); process.exit(1); }
stats.keptFirst = firstItems.length;

function balance(list) {
  const out = [];
  const years = [...new Set(list.map((it) => it.case_decided.slice(0, 4)))].sort();
  for (const y of years) {
    const inYear = list.filter((it) => it.case_decided.startsWith(y));
    const nej = inYear.filter((it) => key(it) === 'Nej'), ja = inYear.filter((it) => key(it) === 'Ja');
    out.push(...nej, ...shuffle(ja).slice(0, nej.length));
  }
  return out.sort((a, b) => a.id.localeCompare(b.id));
}
const strip = ({ _r, _w, ...it }) => it;
const isVal = (it) => it.case_decided >= VAL_FROM;
const pool = items.filter((it) => !isVal(it));
const balanced = balance(pool); // always run: it draws from the seeded generator, so the validation file below does not depend on --keep-all-train
const train = (KEEP_ALL ? [...pool].sort((a, b) => a.id.localeCompare(b.id)) : balanced).map(strip);
const val = balance(items.filter(isVal)).map(strip);
for (const [name, list] of [['train', train], ['val', val]]) {
  fs.writeFileSync(`${PREFIX}_${name}.jsonl`, list.map((it) => JSON.stringify(it)).join('\n') + '\n');
  stats[name] = { items: list.length, Ja: list.filter((it) => key(it) === 'Ja').length, decisions: new Set(list.map((it) => it.source_eli)).size };
}
console.log(JSON.stringify(stats));
