// Join test item files into one and give every item a `series`: the group of decisions it should be resampled with
// when a score's interval is computed (tools/score_models.mjs). Two decisions are in one series when a question of
// one is near-identical to a question of the other (word overlap of 75% or more) or their facts share 30% or more of
// the 8-word runs of the shorter one; series are closed under that relation. A decision on its own is its own series.
// Nothing is dropped and no other field is changed.
//
//   node tools/merge_test_sets.mjs items/auto_skat_v3_test_law.jsonl <more.jsonl ...> --out items/auto_skat_v4_test_law.jsonl
import fs from 'node:fs';

const args = process.argv.slice(2);
const OUT = args[args.indexOf('--out') + 1];
const files = args.filter((a, i) => a !== '--out' && args[i - 1] !== '--out');
const items = files.flatMap((f) => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)));
if (new Set(items.map((it) => it.id)).size !== items.length) { console.error('duplicate ids'); process.exit(1); }

const words = (q) => new Set(q.toLowerCase().match(/\p{L}{3,}/gu) || []);
const jaccard = (a, b) => { let n = 0; for (const w of a) if (b.has(w)) n++; return n / (a.size + b.size - n || 1); };
const runs = (s) => { const w = s.toLowerCase().replace(/[^a-zæøå0-9§ ]+/g, ' ').split(/\s+/).filter(Boolean); const g = new Set(); for (let i = 0; i + 8 <= w.length; i++) g.add(w.slice(i, i + 8).join(' ')); return g; };
const shared = (a, b) => { let n = 0; for (const g of a) if (b.has(g)) n++; return n / (Math.min(a.size, b.size) || 1); };

const parent = new Map(items.map((it) => [it.source_eli, it.source_eli]));
const find = (x) => { while (parent.get(x) !== x) x = parent.get(x); return x; };
const sig = items.map((it) => ({ eli: it.source_eli, words: words(it.question), facts: runs(it.context) }));
for (let i = 0; i < sig.length; i++) for (let j = i + 1; j < sig.length; j++) {
  if (sig[i].eli === sig[j].eli || find(sig[i].eli) === find(sig[j].eli)) continue;
  if (jaccard(sig[i].words, sig[j].words) >= 0.75 || shared(sig[i].facts, sig[j].facts) >= 0.3) {
    const [a, b] = [find(sig[i].eli), find(sig[j].eli)].sort();
    parent.set(b, a);
  }
}
const out = items.map((it) => ({ ...it, series: find(it.source_eli) }));
fs.writeFileSync(OUT, out.map((it) => JSON.stringify(it)).join('\n') + '\n');
const sizes = {};
for (const eli of parent.keys()) sizes[find(eli)] = (sizes[find(eli)] || 0) + 1;
const ja = out.filter((it) => it.options[it.answer] === 'Ja').length;
console.log(JSON.stringify({ items: out.length, ja, nej: out.length - ja, decisions: parent.size, series: Object.keys(sizes).length,
  seriesOfSeveralDecisions: Object.values(sizes).filter((n) => n > 1).length, largestSeries: Math.max(...Object.values(sizes)) }));
