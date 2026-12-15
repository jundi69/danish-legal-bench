// Compare the independent model checks with the answer keys in items/pilot_v0.jsonl.
// Usage: node tools/score_checks.mjs <key_out.jsonl>... --blind <blind_out.jsonl>
// Key check: share of items where a fresh model, reading the source, picked the keyed answer.
// No-context check: share answered right from question + options alone, against chance (1/number of options).
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const read = (f) => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const items = Object.fromEntries(read(`${ROOT}items/pilot_v0.jsonl`).map((i) => [i.id, i]));
const args = process.argv.slice(2);
const b = args.indexOf('--blind');
const keyFiles = b < 0 ? args : args.slice(0, b);
const blindFile = b < 0 ? null : args[b + 1];
const group = (i) => (i.authority === 'Skatterådet' ? 'Skatterådet' : i.authority === 'Folketingets Ombudsmand' ? 'Ombudsmand' : 'Ankestyrelsen m.fl.');

const key = keyFiles.flatMap(read);
const disagree = key.filter((k) => items[k.id] && k.answer !== items[k.id].answer);
const unfair = key.filter((k) => k.fair === false);
console.log(`key check: ${key.length - disagree.length}/${key.length} agree with the key`);
for (const k of disagree) console.log(`  DISAGREE ${k.id}: key ${items[k.id].answer}, checker ${k.answer} (${k.confidence}) ${k.note || ''}`);
for (const k of unfair) console.log(`  UNFAIR ${k.id}: ${k.note || ''}`);

if (blindFile) {
  const per = {};
  for (const r of read(blindFile)) {
    const it = items[r.id]; if (!it) continue;
    const g = group(it); per[g] ??= { n: 0, right: 0, chance: 0 };
    per[g].n++; per[g].chance += 1 / Object.keys(it.options).length;
    if (r.answer === it.answer) per[g].right++;
  }
  for (const [g, s] of Object.entries(per))
    console.log(`no-context ${g}: ${s.right}/${s.n} right (chance ${(s.chance).toFixed(1)})`);
}
