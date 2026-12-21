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
//      is two-thirds Ja and the base model already says Ja too often.
//
//   node tools/make_sft_split.mjs items/auto_skat_v4_train_sft.jsonl --test items/auto_skat_v1_test.jsonl,items/auto_skat_v4_test_law.jsonl \
//        [--val-from 2024-07-01] [--seed 20261220] [--out-prefix items/auto_skat_v4_sft]
import fs from 'node:fs';

const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const VALUED = new Set(['--test', '--val-from', '--seed', '--out-prefix']);
const IN = args.find((a, i) => !a.startsWith('--') && !VALUED.has(args[i - 1]));
const TEST = opt('--test', 'items/auto_skat_v1_test.jsonl');
const VAL_FROM = opt('--val-from', '2024-07-01');
const PREFIX = opt('--out-prefix', 'items/auto_skat_v4_sft');
let seed = Number(opt('--seed', 20261220));
const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const shuffle = (a) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const read = (f) => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));

const toks = (s) => s.toLowerCase().match(/\p{L}+|\d+/gu) || [];
const runs5 = (s) => { const t = toks(s), r = new Set(); for (let i = 0; i + 5 <= t.length; i++) r.add(t.slice(i, i + 5).join(' ')); return r; };
const share = (a, b) => { if (!a.size) return 0; let n = 0; for (const x of a) if (b.has(x)) n++; return n / a.size; }; // of a, in b
const words = (q) => new Set(q.toLowerCase().match(/\p{L}{3,}/gu) || []);
const jaccard = (a, b) => { let n = 0; for (const w of a) if (b.has(w)) n++; return n / (a.size + b.size - n || 1); };
const key = (it) => it.options[it.answer];

const stats = {};
let items = read(IN).map((it) => ({ ...it, _r: runs5(it.context), _w: words(it.question) }));
stats.in = items.length;

const testItems = TEST.split(',').flatMap(read); // --test takes a comma-separated list
const testStart = testItems.map((it) => it.case_decided).sort()[0];
items = items.filter((it) => it.case_decided < testStart);
stats.testStart = testStart; stats.beforeTestStart = items.length;
const test = testItems.map((it) => runs5(it.context));
items = items.filter((it) => !test.some((t) => share(t, it._r) >= 0.3 || share(it._r, t) >= 0.3));
stats.afterTestOverlap = items.length;

const reps = [];
items = items.filter((it) => {
  if (reps.some((r) => r.source_eli !== it.source_eli && (jaccard(r._w, it._w) >= 0.75 || share(it._r, r._r) >= 0.5 || share(r._r, it._r) >= 0.5))) return false;
  reps.push(it); return true;
});
stats.afterSeries = items.length;

const perDoc = {};
items = shuffle(items).filter((it) => (perDoc[it.source_eli] = (perDoc[it.source_eli] || 0) + 1) <= 3);
stats.afterPerDecisionCap = items.length;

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
const train = balance(items.filter((it) => !isVal(it))).map(strip);
const val = balance(items.filter(isVal)).map(strip);
for (const [name, list] of [['train', train], ['val', val]]) {
  fs.writeFileSync(`${PREFIX}_${name}.jsonl`, list.map((it) => JSON.stringify(it)).join('\n') + '\n');
  stats[name] = { items: list.length, Ja: list.filter((it) => key(it) === 'Ja').length, decisions: new Set(list.map((it) => it.source_eli)).size };
}
console.log(JSON.stringify(stats));
