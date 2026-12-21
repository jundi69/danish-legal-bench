// Build yes/no items automatically from Skatterådet's binding answers (bindende svar), with no model involved.
//
// A binding answer on Retsinformation lists the questions asked ("## Spørgsmål"), then one answer line per question
// ("## Svar": Ja, Nej, ...), then the facts ("## Beskrivelse af de faktiske forhold"), the applicant's view, the
// tax agency's recommendation and the council's decision. Each item here is one question with the facts section as
// its context and the council's answer as its key. Left out, so the item cannot carry the answer:
//   - the summary at the top of the document (it states the outcome),
//   - everything after the facts (the applicant's view, the recommendation, the reasoning).
// Skipped: answers other than a plain Ja or Nej ("Ja, se dog ...", "Bortfalder", "Afvises"), questions that refer
// to another question ("Hvis spørgsmål 1 ..."), documents whose question and answer counts differ, documents that
// mention dental care, facts longer than --max-chars, and documents listed in --exclude (the hand-built pilot).
// Decisions are selected by their decision date (DiesSigni), not by when Retsinformation published them: many
// binding answers appear on Retsinformation months after the council's meeting, and on skat.dk before that.
// --balanced also drops exact duplicates and keeps one item per cluster of near-identical questions or identical
// facts (a series of decisions on the same issue), at most 2 per decision, then equal Ja and Nej.
// (Fixes after an independent review on 2026-12-20: decision-date filter, non-bold headings, more leak phrases,
// duplicates and clusters.)
//
//   node tools/build_auto_items.mjs --from 2025-07-01 [--to 2026-12-31] [--max-chars 14000] \
//        [--exclude items/pilot_v0.jsonl] [--balanced | --series [--not-near <files>]] [--out items/auto_skat_v1.jsonl]
//        [--index data/index_dynaword.jsonl]   (decisions from tools/dynaword_skat_to_text.py, dated by year only)
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const FROM = opt('--from', '2025-07-01');
const TO = opt('--to', '9999-12-31');
const MAX = Number(opt('--max-chars', 14000));
const EXCLUDE = opt('--exclude', `${ROOT}items/pilot_v0.jsonl`);
const OUT = opt('--out', `${ROOT}items/auto_skat_v1.jsonl`);
const TEXT = opt('--text-dir', `${ROOT}data/text`);
const POINTER_ANSWERS = args.includes('--pointer-answers');
const BALANCED = args.includes('--balanced'); // at most 2 items per decision, then equal Ja and Nej, seeded
const SEED = Number(opt('--seed', 20261220));
// Facts that quote an answer, a recommendation or the applicant's expected answer (found by reading every flagged
// item of the first build): such items are dropped, not edited.
const LEAK = /besvares med|besvare\p{L}*\s[^.\n]{0,60}med\s+"?(ja|nej)\b|besvares (bekræftende|benægtende)|skal besvares|stadfæst|^\s*(Ja|Nej)\.?\s*$|Skattestyrelsens (forslag|indstilling)|forslag til afgørelse|svaret (bekræftende|benægtende)|bekræftede Skatterådet|Skatterådet bekræftede|Skatterådet har (svaret|bekræftet)/imu;
const DENTAL = /(?<![a-zæøå])tand|tandpleje|tandlæge|tandbehandl|tandskade|odontolog/i;

const index = fs.readFileSync(opt('--index', `${ROOT}data/index.jsonl`), 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const excluded = new Set(fs.existsSync(EXCLUDE) ? fs.readFileSync(EXCLUDE, 'utf8').split('\n').filter(Boolean)
  .map((l) => JSON.parse(l).source_eli) : []);
const all = index.filter((r) => r.type.startsWith('AFG') && r.authority === 'Skatterådet');
const noDate = all.filter((r) => !r.signed).length;
const docs = all.filter((r) => r.signed && r.signed >= FROM && r.signed <= TO);

// The body of a section, up to the next "## " heading or the next known section name. Some documents set these
// headings in plain text, so a heading is either "## Name" or a line holding only "Name" or "Name:".
const NEXT = /^(## |(Spørgsmål|Svar|Beskrivelse af de faktiske forhold)\s*:?\s*$)/m;
const section = (t, re) => {
  const m = t.match(new RegExp(`^(?:## )?(?:${re})\\s*:?\\s*$`, 'm'));
  if (!m) return null;
  const rest = t.slice(m.index + m[0].length);
  const end = rest.search(NEXT);
  return (end < 0 ? rest : rest.slice(0, end)).trim();
};
// Facts run from their heading to the first of the later sections, so sub-headings inside the facts are kept.
const facts = (t) => {
  const m = t.match(/^(## )?Beskrivelse af de faktiske forhold\s*:?\s*$/m);
  if (!m) return null;
  const rest = t.slice(m.index + m[0].length);
  const end = rest.search(/^(## )?(Spørgers opfattelse|(Skattestyrelsens|SKATs|SKATS|SKAT's|Skatteministeriets) indstilling|Skatterådets afgørelse|Lovgrundlag)/m);
  return (end < 0 ? null : rest.slice(0, end)).trim();
};
const lines = (s) => s.split('\n').map((l) => l.trim()).filter(Boolean);
const ANSWER = /^(\d+[.)]\s*)?(Ja|Nej|Bortfalder|Afvises)\b(.*)$/i;
// A question line is numbered ("1. ...") or ends with a question mark.
const QUESTION = /^\d+[.)]\s|\?\s*$/;

const stats = { decisions: all.length, noDate, docs: docs.length, excluded: 0, noText: 0, dental: 0, noSections: 0, countMismatch: 0, items: 0,
  skipQualified: 0, skipOther: 0, skipRefers: 0, skipLong: 0 };
const items = [];
for (const r of docs) {
  if (excluded.has(r.eli)) { stats.excluded++; continue; }
  const stem = r.eli.replace(/^eli\//, '').replaceAll('/', '_');
  const p = `${TEXT}/${stem}.txt`;
  if (!fs.existsSync(p)) { stats.noText++; continue; }
  const t = fs.readFileSync(p, 'utf8');
  if (DENTAL.test(t)) { stats.dental++; continue; }
  const qs = section(t, 'Spørgsmål'), sv = section(t, 'Svar'), f = facts(t);
  if (!qs || !sv || !f) { stats.noSections++; continue; }
  const questions = lines(qs).filter((l) => QUESTION.test(l));
  const answers = lines(sv).filter((l) => ANSWER.test(l));
  if (!questions.length || questions.length !== answers.length) { stats.countMismatch++; continue; }
  questions.forEach((q, i) => {
    const [, , word, tail] = answers[i].match(ANSWER);
    // --pointer-answers: "Ja, se indstilling og begrundelse" also counts as plain (a bare pointer to the reasoning,
    // common before 2011). "Ja, se dog ..." stays a qualified answer.
    const plain = /^\s*\.?\s*$/.test(tail) || (POINTER_ANSWERS
      && /^[.,]? ?se (SKATs |SKATS |Skattestyrelsens |Skatteministeriets )?(sagsfremstilling og begrundelse|indstilling(en)?( og begrundelse)?|begrundelse[n]?)\.?\s*$/i.test(tail));
    if (!/^(ja|nej)$/i.test(word)) { stats.skipOther++; return; }
    if (!plain) { stats.skipQualified++; return; }
    if (/spørgsmål\s+\d|^(\d+[.)]\s*)?(Hvis|Såfremt|Forudsat|I tilfælde af)\b/i.test(q)) { stats.skipRefers++; return; }
    // The decision's question list repeats one question's text for another (the source's own error): the text no
    // longer says what was asked, so both are skipped.
    const bare = (s) => s.replace(/^\d+[.)]\s*/, '').trim();
    if (questions.filter((o) => bare(o) === bare(q)).length > 1) { stats.skipRepeated = (stats.skipRepeated || 0) + 1; return; }
    if (f.length > MAX) { stats.skipLong++; return; }
    if (LEAK.test(f)) { stats.skipLeak = (stats.skipLeak || 0) + 1; return; }
    const key = word[0].toUpperCase() + word.slice(1).toLowerCase();
    items.push({
      id: `auto_${stem}-${i + 1}`, source_eli: r.eli, authority: 'Skatterådet', published: r.published,
      case_decided: r.signed, outcome_class: key.toLowerCase(), area: 'skat', context: f, rules: '',
      question: q.replace(/^\d+[.)]\s*/, ''), options: { A: 'Ja', B: 'Nej' }, answer: key === 'Ja' ? 'A' : 'B',
      evidence: [answers[i]], drafted_by: 'auto:tools/build_auto_items.mjs', review: 'unreviewed',
    });
  });
}
let out = items;
if (BALANCED) {
  let seed = SEED;
  const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  const shuffle = (a) => { const b = a.slice(); for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; };
  // Clusters: identical facts, or questions whose word sets overlap by 75% or more (names and numbers ignored).
  const words = (q) => new Set(q.toLowerCase().match(/\p{L}{3,}/gu) || []);
  const jaccard = (a, b) => { let n = 0; for (const w of a) if (b.has(w)) n++; return n / (a.size + b.size - n || 1); };
  const reps = [];
  for (const it of items) {
    const w = words(it.question);
    const hit = reps.find((r) => r.context === it.context || jaccard(r.words, w) >= 0.75);
    if (hit) it.cluster = hit.id; else { it.cluster = it.id; reps.push({ id: it.id, words: w, context: it.context }); }
  }
  stats.clusters = reps.length;
  const perDoc = {}, perCluster = {};
  const capped = shuffle(items).filter((it) => (perCluster[it.cluster] = (perCluster[it.cluster] || 0) + 1) <= 1
    && (perDoc[it.source_eli] = (perDoc[it.source_eli] || 0) + 1) <= 2);
  const ja = capped.filter((it) => it.answer === 'A'), nej = capped.filter((it) => it.answer === 'B');
  const k = Math.min(ja.length, nej.length);
  out = [...ja.slice(0, k), ...nej.slice(0, k)].sort((a, b) => a.id.localeCompare(b.id));
  stats.balanced = out.length;
}
// --series: for a test set that keeps the source's mix of answers. One decision per series, then at most 2 items per
// decision, in id order. Two decisions are a series when a question of one is near-identical to a question of the
// other (word overlap of 75% or more), or their facts share 30% or more of the 8-word runs of the shorter one
// (sibling applicants on the same matter). --not-near <files> also drops items in a series with an item of those files.
if (args.includes('--series')) {
  const words = (q) => new Set(q.toLowerCase().match(/\p{L}{3,}/gu) || []);
  const jaccard = (a, b) => { let n = 0; for (const w of a) if (b.has(w)) n++; return n / (a.size + b.size - n || 1); };
  const runs = (s) => { const w = s.toLowerCase().replace(/[^a-zæøå0-9§ ]+/g, ' ').split(/\s+/).filter(Boolean); const g = new Set(); for (let i = 0; i + 8 <= w.length; i++) g.add(w.slice(i, i + 8).join(' ')); return g; };
  const shared = (a, b) => { let n = 0; for (const g of a) if (b.has(g)) n++; return n / (Math.min(a.size, b.size) || 1); };
  const series = (r, it, w, f) => r.eli !== it.source_eli && (jaccard(r.words, w) >= 0.75 || shared(r.facts, f) >= 0.3);
  const other = opt('--not-near', '').split(',').filter(Boolean)
    .flatMap((f) => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)))
    .map((it) => ({ eli: it.source_eli, words: words(it.question), facts: runs(it.context) }));
  const kept = [], perDoc = {};
  for (const it of items.slice().sort((a, b) => a.id.localeCompare(b.id))) {
    const w = words(it.question), f = runs(it.context);
    if (other.some((r) => series(r, it, w, f))) { stats.nearOther = (stats.nearOther || 0) + 1; continue; }
    if (kept.some((r) => series(r, it, w, f))) { stats.inSeries = (stats.inSeries || 0) + 1; continue; }
    if ((perDoc[it.source_eli] = (perDoc[it.source_eli] || 0) + 1) > 2) { stats.overCap = (stats.overCap || 0) + 1; continue; }
    kept.push({ eli: it.source_eli, words: w, facts: f, it });
  }
  out = kept.map((r) => r.it);
}
stats.items = items.length;
fs.writeFileSync(OUT, out.map((it) => JSON.stringify(it)).join('\n') + '\n');
const ja = out.filter((it) => it.answer === 'A').length;
console.log(JSON.stringify(stats));
console.log(`${out.length} items from ${new Set(out.map((i) => i.source_eli)).size} decisions: ${ja} Ja, ${out.length - ja} Nej -> ${OUT.replace(ROOT, '')}`);
