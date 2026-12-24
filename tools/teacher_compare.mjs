// Compare blind teachers on the same questions, and list the questions a teacher misses (for the reward step).
//
//   node tools/teacher_compare.mjs --run teacher-blind-v1 --models openai/gpt-6.1-sol,anthropic/claude-sonnet-5.5 \
//        [--also teacher-pilot-2026-12-23] [--items items/auto_skat_v6_sft_train.jsonl]
//
// Reads results/<run>/blind*__<model>.jsonl (and the same files in --also folders, for earlier tries). Every row
// without an error is one try at one question; a row copied between folders (same id and time) counts once.
// Teachers are compared on their FIRST try, and only on the questions every compared teacher answered.
// Writes results/<run>/hard_cases.json: per teacher, every question not right at the first try, with all tries.
// A question "missed at first try" is not yet a hard case in the sense of eXTC (arXiv 2605.29076, sec. 3.3),
// which is a question wrong on all four tries; the status field says which it is.
import fs from 'node:fs';
import path from 'node:path';
import { loadTries, modelTail, readRows as rd } from './teacher_tries.mjs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const RUN = opt('--run', '');
const MODELS = (opt('--models', '') || '').split(',').filter(Boolean);
const ALSO = (opt('--also', '') || '').split(',').filter(Boolean);
const ITEMS = opt('--items', `${ROOT}items/auto_skat_v6_sft_train.jsonl`);
if (!RUN || !MODELS.length) { console.error('give --run and --models a,b'); process.exit(2); }

const all = rd(ITEMS);
const nJa = all.filter((it) => it.options[it.answer] === 'Ja').length, nNej = all.length - nJa;
const med = (a) => { if (!a.length) return null; const s = a.slice().sort((x, y) => x - y), h = s.length >> 1; return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2; };
const pct = (a, b) => (b ? (100 * a / b).toFixed(1) + '%' : 'n/a');

const state = (r) => (r.finish === 'length' && !r.answer ? 'cut off' : !r.answer ? 'no answer line' : r.correct ? 'right' : 'wrong');
const data = new Map(MODELS.map((m) => [m, loadTries(ROOT, [RUN, ...ALSO], m).tries]));  // id -> tries in time order
const inRunSets = new Map(MODELS.map((m) => [m, new Set(rd(path.join(ROOT, 'results', RUN, `blind${modelTail(m)}`)).filter((r) => !r.error).map((r) => r.id))]));
const inRun = (m) => inRunSets.get(m);
const common = [...inRun(MODELS[0])].filter((id) => MODELS.every((m) => inRun(m).has(id))).sort();
console.log(`run ${RUN}; questions every teacher answered: ${common.length}; training file: ${nJa} Ja, ${nNej} Nej`);

for (const m of MODELS) {
  const first = common.map((id) => data.get(m).get(id)[0]);
  const c = { Ja: {}, Nej: {} };
  for (const r of first) c[r.key][state(r)] = (c[r.key][state(r)] || 0) + 1;
  const n = (k) => first.filter((r) => r.key === k).length, right = (k) => c[k].right || 0;
  const kept = right('Ja') / n('Ja') * nJa + right('Nej') / n('Nej') * nNej;
  const cost = first.reduce((t, r) => t + (r.cost || 0), 0);
  const words = first.map((r) => (r.text || '').trim().split(/\s+/).length);
  const lastLine = first.filter((r) => /svar\**\s*:\s*\**\s*(ja|nej)\W*$/iu.test((r.text || '').trim())).length;
  const odd = first.filter((r) => /[\ufffd\u3040-\u30ff\u4e00-\u9fff]/u.test(r.text || '')).length;
  console.log(`\n${m}`);
  for (const k of ['Ja', 'Nej']) console.log(`  key ${k}: ${n(k)} questions; ${Object.entries(c[k]).map(([s, v]) => `${s} ${v}`).join(', ')}; right ${pct(right(k), n(k))}`);
  console.log(`  right at first try ${right('Ja') + right('Nej')} of ${first.length}; expected kept texts on all ${all.length}: about ${Math.round(kept)} (Ja ${Math.round(right('Ja') / n('Ja') * nJa)}, Nej ${Math.round(right('Nej') / n('Nej') * nNej)})`);
  console.log(`  cost $${cost.toFixed(3)} = $${(cost / first.length).toFixed(4)} per question, $${(cost / Math.max(1, right('Ja') + right('Nej'))).toFixed(4)} per kept text; full run about $${(cost / first.length * all.length).toFixed(1)}`);
  console.log(`  hidden thinking tokens, median ${med(first.map((r) => r.usage?.completion_tokens_details?.reasoning_tokens ?? 0))}; words, median ${med(words)}, over 150 words: ${words.filter((w) => w > 150).length}; answer line last: ${lastLine}; texts with a wrong or foreign character: ${odd}`);
}

for (let i = 0; i < MODELS.length; i++) for (let j = i + 1; j < MODELS.length; j++) {
  const [a, b] = [MODELS[i], MODELS[j]];
  let both = 0, onlyA = 0, onlyB = 0, none = 0, same = 0;
  for (const id of common) {
    const x = data.get(a).get(id)[0], y = data.get(b).get(id)[0];
    if (x.answer && x.answer === y.answer) same++;
    if (x.correct && y.correct) both++; else if (x.correct) onlyA++; else if (y.correct) onlyB++; else none++;
  }
  const d = onlyA + onlyB, lo = Math.min(onlyA, onlyB);
  let p = 0; for (let k = 0, c = 1; k <= lo; c *= (d - k) / (k + 1), k++) p += c / 2 ** d;  // c is d choose k
  console.log(`\n${a} against ${b}: both right ${both}, only the first ${onlyA}, only the second ${onlyB}, neither ${none}; same answer on ${same} of ${common.length}; exact sign test on the ${d} they split on: p = ${Math.min(1, 2 * p).toFixed(3)}`);
}

const hard = { run: RUN, made: new Date().toISOString(), note: 'Questions a blind teacher did not get right at its first try, with every try on record. status "wrong on all N tries" with N = 4 is a hard case in the sense of eXTC sec. 3.3; "missed at first try" has had one try only.', teachers: {} };
for (const m of MODELS) {
  const rows = [];
  for (const [id, t] of data.get(m)) {
    if (!inRun(m).has(id) || state(t[0]) === 'right') continue;
    const anyRight = t.some((r) => r.correct);
    rows.push({ id, key: t[0].key, tries: t.map((r) => ({ at: r.at, answer: r.answer, state: state(r) })),
      status: anyRight ? `right at try ${t.findIndex((r) => r.correct) + 1}` : t.length === 1 ? 'missed at first try' : `wrong on all ${t.length} tries` });
  }
  rows.sort((a, b) => (a.id < b.id ? -1 : 1));
  hard.teachers[m] = rows;
  const by = {}; for (const r of rows) by[r.status.replace(/try \d+$/, 'a later try')] = (by[r.status.replace(/try \d+$/, 'a later try')] || 0) + 1;
  console.log(`\nnot right at first try, ${m}: ${rows.length} (${Object.entries(by).map(([s, v]) => `${s}: ${v}`).join('; ')})`);
}
const missAll = common.filter((id) => MODELS.every((m) => state(data.get(m).get(id)[0]) !== 'right'));
hard.missed_by_every_teacher_at_first_try = missAll;
console.log(`missed by every compared teacher at first try: ${missAll.length} of ${common.length}`);
fs.writeFileSync(path.join(ROOT, 'results', RUN, 'hard_cases.json'), JSON.stringify(hard, null, 1));
console.log(`wrote results/${RUN}/hard_cases.json`);
