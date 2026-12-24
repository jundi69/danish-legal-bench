// Build a training file whose targets are a blind teacher's kept texts.
//
//   node tools/teacher_to_sft.mjs --run teacher-blind-v1 --model openai/gpt-6.1-sol --out train/skat-sft-v7-teacher \
//        [--also teacher-pilot-2026-12-23] [--base train/skat-sft-v6/train.jsonl]
//
// For every row of the base training file (the exact scoring prompt and the agency's own target), the teacher's
// FIRST try that ends in the authority's answer becomes the target. The prompt is unchanged, so the student is
// trained on the prompt it is scored on. A row whose teacher never reached the answer gets no target and is listed
// as a hard case instead (eXTC, arXiv 2605.29076, sec. 3.3). Writes:
//   <out>/train_first.jsonl   rows whose teacher was right at the first try
//   <out>/train_all.jsonl     those plus rows rescued at a later try (field teacher.try says which)
//   <out>/hard.jsonl          rows with no kept text: id, key, number of tries
//   <out>/build.json          counts and hashes
// A kept text must parse to the key by the scoring rule, end with its answer line, and hold no wrong character.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { loadTries, readRows as rd } from './teacher_tries.mjs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const RUN = opt('--run', ''), MODEL = opt('--model', ''), OUT = opt('--out', '');
const ALSO = (opt('--also', '') || '').split(',').filter(Boolean);
const BASE = opt('--base', 'train/skat-sft-v6/train.jsonl');
if (!RUN || !MODEL || !OUT) { console.error('give --run, --model and --out'); process.exit(2); }

const sha = (f) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const answerOf = (text) => { const m = [...(text || '').matchAll(/svar\**\s*:\s*\**\s*(ja|nej)\b/giu)]; return m.length ? (m[m.length - 1][1].toLowerCase() === 'ja' ? 'Ja' : 'Nej') : null; };
const { tries, sources } = loadTries(ROOT, [RUN, ...ALSO], MODEL, { strict: true });

const base = rd(path.join(ROOT, BASE));
const first = [], all = [], hard = [], dropped = [];
for (const row of base) {
  const key = answerOf(row.messages[2].content), t = tries.get(row.id) || [];
  if (!key) throw new Error(`no answer line in the base target of ${row.id}`);
  const i = t.findIndex((r) => r.correct);
  if (i < 0) { hard.push({ id: row.id, key, tries: t.length, answers: t.map((r) => r.answer) }); continue; }
  const text = t[i].text.trim();
  const lastLine = /(^|\n)\s*\**svar\**\s*:\s*\**\s*(ja|nej)\**\.?\s*$/iu.test(text);
  if (t[i].key !== key || answerOf(text) !== key || !lastLine || /[\ufffd\u3040-\u30ff\u4e00-\u9fff]/u.test(text)) { dropped.push({ id: row.id, try: i + 1 }); continue; }
  const out = { id: row.id, messages: [row.messages[0], row.messages[1], { role: 'assistant', content: text }],
    teacher: { model: MODEL, try: i + 1, at: t[i].at, words: text.split(/\s+/).length } };
  all.push(out);
  if (i === 0) first.push(out);
}
const dir = path.join(ROOT, OUT);
fs.mkdirSync(dir, { recursive: true });
const write = (name, rows) => { fs.writeFileSync(path.join(dir, name), rows.map((r) => JSON.stringify(r)).join('\n') + '\n'); return sha(path.join(dir, name)); };
const count = (rows) => ({ rows: rows.length, ja: rows.filter((r) => answerOf(r.messages[2].content) === 'Ja').length, nej: rows.filter((r) => answerOf(r.messages[2].content) === 'Nej').length });
const build = { made: new Date().toISOString(), run: RUN, model: MODEL, base: BASE, base_sha256: sha(path.join(ROOT, BASE)), base_rows: base.length, sources,
  train_first: { ...count(first), sha256: write('train_first.jsonl', first) },
  train_all: { ...count(all), by_try: [1, 2, 3, 4].map((k) => all.filter((r) => r.teacher.try === k).length), sha256: write('train_all.jsonl', all) },
  hard: { rows: hard.length, ja: hard.filter((r) => r.key === 'Ja').length, nej: hard.filter((r) => r.key === 'Nej').length, by_tries: hard.reduce((m, r) => ((m[r.tries] = (m[r.tries] || 0) + 1), m), {}), sha256: write('hard.jsonl', hard) },
  dropped_by_form_check: dropped };
fs.writeFileSync(path.join(dir, 'build.json'), JSON.stringify(build, null, 1));
console.log(JSON.stringify({ ...build, sources: sources.length }, null, 1));
