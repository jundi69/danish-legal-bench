// Check items/*.jsonl against ITEM_RULES.md: schema, date cut, dental exclusion, evidence quotes found
// verbatim in the source text, no give-away words or long copied runs from the source's opening summary,
// at most 2 items per document, answer-letter balance. Exits 1 on any hard failure.
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const CUT = '2025-07-01';
// "tand" alone would hit standard, tilstand, afstand; match word-initial tand or dental compounds anywhere.
const DENTAL = /(?<![a-zæøå])tand|tandpleje|tandlæge|tandbehandl|tandskade|odontolog/i;
const GIVEAWAY = /(?<![\p{L}])(medhold|stadfæst\p{L}*|hjemvis\p{L}*|ændre[rt]?|ændring\p{L}*|kritik\p{L}*|kritisab\p{L}*|beklagel\p{L}*|i strid med)(?![\p{L}])/iu;
const TEMPLATE_APPEAL = /^Blev (.*) helt eller delvist ændret, ophævet eller hjemvist til fornyet behandling\?$/;
const TEMPLATE_FOB = /^Fandt ombudsmanden grundlag for at kritisere (.*) eller for at henstille, at sagen blev genoptaget\?$/;
const RESTATED = /sammenskriv/i; // hard: a restatement of older material
const MAYBE_RESTATED = /(?<![\p{L}])(erstatter|kasseret|kasseres|kasserer)(?![\p{L}])/iu; // soft: erstatte also means compensate
const index = Object.fromEntries(fs.readFileSync(`${ROOT}data/index.jsonl`, 'utf8').split('\n').filter(Boolean)
  .map((l) => JSON.parse(l)).map((r) => [r.eli, r]));
const norm = (s) => s.replace(/[“”„"«»]/g, '"').replace(/[‘’]/g, "'").replace(/\s+/g, ' ').trim();
const words = (s) => norm(s).toLowerCase().split(' ');

const file = process.argv[2] || `${ROOT}items/pilot_v0.jsonl`;
const items = fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l, i) => {
  try { return JSON.parse(l); } catch { console.log(`line ${i + 1}: not JSON`); process.exitCode = 1; return null; }
}).filter(Boolean);

const fail = [], warn = [], perDoc = {}, letters = {}, ids = new Set();
for (const it of items) {
  const p = (m) => fail.push(`${it.id}: ${m}`);
  for (const k of ['id', 'source_eli', 'authority', 'published', 'case_decided', 'outcome_class', 'area', 'context', 'question', 'options', 'answer', 'evidence', 'drafted_by', 'review'])
    if (it[k] === undefined || it[k] === '') p(`missing ${k}`);
  // Dates and authority come from Retsinformation's own metadata, not from what the drafter typed.
  const meta = index[it.source_eli];
  if (!meta) p('source not in data/index.jsonl');
  else {
    if (meta.published !== it.published) p(`published ${it.published} but Retsinformation says ${meta.published}`);
    if (meta.authority && meta.authority !== it.authority) p(`authority ${it.authority} but Retsinformation says ${meta.authority}`);
  }
  if (!(it.case_decided >= CUT)) p(`concrete case decided ${it.case_decided}, before ${CUT}`);
  if (ids.has(it.id)) p('duplicate id'); ids.add(it.id);
  const stem = (it.source_eli || '').replace(/^eli\//, '').replaceAll('/', '_');
  const txtPath = `${ROOT}data/text/${stem}.txt`;
  if (!fs.existsSync(txtPath)) { p(`no source text ${stem}`); continue; }
  const src = norm(fs.readFileSync(txtPath, 'utf8'));
  if (!(it.published >= CUT)) p(`published ${it.published} before ${CUT}`);
  if (DENTAL.test(src)) p('source mentions dental care');
  if (RESTATED.test(src)) p('source restates older material (sammenskriv)');
  if (MAYBE_RESTATED.test(src)) warn.push(`${it.id}: source says "${src.match(MAYBE_RESTATED)[0]}"; confirm it does not replace older material`);
  const keys = it.options ? Object.keys(it.options).sort().join('') : '';
  if (keys !== 'ABCD' && keys !== 'AB') p('options must be A-D, or A-B for a yes/no binding answer');
  if (!keys.includes(it.answer) || it.answer.length !== 1) p(`answer must be one of ${keys}`);
  if (!Array.isArray(it.evidence) || !it.evidence.length) p('no evidence');
  for (const q of it.evidence || []) if (!src.includes(norm(q))) p(`evidence not verbatim in source: "${q.slice(0, 60)}..."`);
  // The yes/no templates name the outcomes being asked about ("ændret", "kritisere"), which does not reveal
  // the answer; scan only the varying part of a templated question, and all of any other question.
  const q = (it.question || '').replace(TEMPLATE_APPEAL, '$1').replace(TEMPLATE_FOB, '$1');
  if (GIVEAWAY.test(it.context || '')) p(`context has give-away word: ${it.context.match(GIVEAWAY)[0]}`);
  if (GIVEAWAY.test(q)) p(`question has give-away word: ${q.match(GIVEAWAY)[0]}`);
  if (GIVEAWAY.test(it.rules || '')) warn.push(`${it.id}: rules contain "${it.rules.match(GIVEAWAY)[0]}"; fine if quoted law, not if it states the result`);
  // Long runs copied from the source's opening summary (first ~1200 chars after the title) suggest a leaked result.
  const summary = words(src.slice(src.indexOf(' ', 2), 1200));
  const grams = new Set(summary.map((_, i) => summary.slice(i, i + 8).join(' ')).filter((g) => g.split(' ').length === 8));
  const cw = words(it.context);
  const hit = cw.map((_, i) => cw.slice(i, i + 8).join(' ')).find((g) => grams.has(g));
  if (hit) warn.push(`${it.id}: context copies 8+ words from the source's opening summary: "${hit}"`);
  const n = it.context ? it.context.split(/\s+/).length : 0;
  if (n < 60 || n > 350) warn.push(`${it.id}: context is ${n} words`);
  perDoc[stem] = (perDoc[stem] || 0) + 1;
  letters[it.answer] = (letters[it.answer] || 0) + 1;
}
for (const [d, n] of Object.entries(perDoc)) if (n > 2) fail.push(`${d}: ${n} items (max 2)`);

console.log(`${items.length} items from ${Object.keys(perDoc).length} documents; answers ${JSON.stringify(letters)}`);
const auth = {}; for (const it of items) auth[it.authority] = (auth[it.authority] || 0) + 1;
console.log(`authorities ${JSON.stringify(auth)}`);
// Prior-only baseline: the score of always guessing the most common outcome.
const oc = {}; for (const it of items) oc[it.outcome_class] = (oc[it.outcome_class] || 0) + 1;
const top = Math.max(0, ...Object.values(oc));
const topAnswer = Math.max(0, ...Object.values(letters));
console.log(`outcomes ${JSON.stringify(oc)}; majority-outcome baseline ${(100 * top / (items.length || 1)).toFixed(0)}%; always-same-answer baseline ${(100 * topAnswer / (items.length || 1)).toFixed(0)}%`);
for (const w of warn) console.log(`WARN ${w}`);
for (const f of fail) console.log(`FAIL ${f}`);
if (fail.length) process.exitCode = 1; else console.log('all hard checks pass');
