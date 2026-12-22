// Add the statute text a binding answer cites to each automatic item, as its `rules`, for a "with law" test.
//
// In a binding answer, "Lovgrundlag, forarbejder og praksis" has one block per question ("## Spørgsmål N", or a
// block shared by several questions: "Spørgsmål 1 og 2", "1, 2 og 3", "1-3", "1a og 1b"). Inside it, the text after
// a "Lovgrundlag" line is the quoted law; it ends where "Forarbejder", "Praksis", "Bemærkninger" or the next block
// starts. Only that law text is kept: preparatory works and practice are left out, because practice summarises other
// rulings and their outcomes. Items whose decision has no such block are left out and counted.
// Decisions before 2017 have no such section; there the same "Lovgrundlag" block sits inside each question's part of
// "SKATs indstilling og begrundelse" and ends at "Praksis", "Begrundelse" or "Indstilling" (read since 2026-12-21,
// for training items only: every test decision has the separate section).
//
// Law text longer than --max-chars is cut at the end. The cap was 8,000 characters until 2026-12-21; decisions list
// their statutes alphabetically, so that cap cut off the very section some questions name (6 of 198 test items).
// It is now 24,000, which keeps the named section in all of those.
//
// Do not rebuild items/auto_skat_v1_test_law.jsonl in place (91 items, 2026-12-20, cap 8,000): the scored runs of
// 2026-12-20 refer to it as committed. items/auto_skat_v4_test_law.jsonl (278 = those 91 questions + 187 more) holds
// the law text built by this version of the tool; rebuild it only before any model has been scored on it.
//
//   node tools/add_law_text.mjs items/auto_skat_v1_test.jsonl --out items/auto_skat_v1_test_law.jsonl [--max-chars 24000]
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const IN = args.find((a) => a.endsWith('.jsonl') && args[args.indexOf(a) - 1] !== '--out');
const OUT = opt('--out', IN.replace(/\.jsonl$/, '_law.jsonl'));
const MAX = Number(opt('--max-chars', 24000));
const TEXT = opt('--text-dir', `${ROOT}data/text`);
// --strict, for decisions whose line breaks were restored by tools/dynaword_skat_to_text.py: an item is dropped, not
// flagged, when its law text holds a leak word, a heading word of the agency's section (a missed heading lets the
// reasoning run into the law text) or a pointer to another question's law (it cannot be resolved without lines).
const STRICT = args.includes('--strict');
const LEAK = /besvares med|besvares (bekræftende|benægtende)|Skatterådet|Skattestyrelsen|SKAT\b|indstill|bekræfte[rs]?\b|nærværende/i;

// Question numbers a block heading covers: "Spørgsmål 2", "Spørgsmål 1 og 2", "Spørgsmål 1, 2 og 3", "Spørgsmål 1-3",
// "Spørgsmål 1 + 2", "Spørgsmål 1 og spørgsmål 2", "Spørgsmål 1-6, og 11", "Spørgsmål 1-5 samt spørgsmål 7".
function covers(heading) {
  const m = heading.match(/^Spørgsmål\s+(.+)$/i);
  if (!m) return [];
  const nums = new Set();
  for (const part of m[1].replace(/spørgsmål/gi, ' ').split(/,|\bog\b|\bsamt\b|\+|&/)) {
    const r = part.trim().match(/^(\d+)\s*[-–]\s*(\d+)$/);
    if (r) for (let k = +r[1]; k <= +r[2]; k++) nums.add(k);
    else { const n = part.trim().match(/^(\d+)/); if (n) nums.add(+n[1]); }
  }
  return [...nums];
}

function lawFor(text, q, depth = 0) {
  let start = text.search(/^(## )?Lovgrundlag, forarbejder og praksis/m);
  let part;
  if (start >= 0) part = text.slice(start);
  else {
    // Decisions before 2017 have no such section: each question's block in the agency's section ("SKATs indstilling
    // og begrundelse") holds "Lovgrundlag", then "Praksis", "Begrundelse" and "Indstilling". Only the law is taken.
    start = text.search(/^(## )?(Skattestyrelsens|SKATs|SKATS|SKAT's|Skatteministeriets) indstilling og begrundelse/m);
    if (start < 0) return '';
    const stop = text.slice(start).search(/^(## )?Skatterådets afgørelse/m);
    part = text.slice(start, stop < 0 ? undefined : start + stop);
  }
  // Block headings are bold ("## Spørgsmål 2") in newer decisions and plain lines ("Spørgsmål 1 - 5") in older ones;
  // a plain line counts only when it is nothing but question numbers, so question text is not taken for a heading.
  const blocks = [...part.matchAll(/^(?:## (Spørgsmål[^\n]*)|(Spørgsmål\s+\d+[a-z]?(?:\s*(?:,\s*og|[-–,+&]|og|samt)\s*(?:[Ss]pørgsmål\s+)?\d+[a-z]?)*\s*[.:]?))$/gm)]
    .map((m) => Object.assign(m, { 1: (m[1] || m[2]).replace(/[.:]$/, '') }));
  // A question can be covered by a shared block ("Spørgsmål 1-5") and by one of its own ("Spørgsmål 2"); the law of
  // every covering block is kept, in the decision's order. (Until 2026-12-21 only the first block was used, which
  // left one test question without the section it names.)
  const laws = [];
  const bodies = [];
  for (let b = 0; b < blocks.length; b++) {
    if (covers(blocks[b][1]).includes(q)) bodies.push(part.slice(blocks[b].index + blocks[b][0].length, b + 1 < blocks.length ? blocks[b + 1].index : undefined));
  }
  // Many decisions, most of them with a single question, put one "Lovgrundlag" block straight under the section
  // heading, with no question heading. That text before the first question heading is used when no block of the
  // question's own gives any law. (Until 2026-12-22 such questions were left out: 198 of 2,439 training questions.)
  // Only when that text holds exactly one "Lovgrundlag" line: two mean a question heading in between was not
  // recognised, and the first block would then be another question's law.
  const lead = part.slice(0, blocks.length ? blocks[0].index : undefined);
  for (const body of [...bodies, lead]) {
    if (body === lead && (laws.length || (lead.match(/^(## )?Lovgrundlag\s*$/gm) || []).length !== 1)) break;
    const lg = body.search(/^(## )?Lovgrundlag\s*$/m);
    if (lg < 0) continue;
    const after = body.slice(lg).replace(/^(## )?Lovgrundlag\s*\n/, '');
    const end = after.search(/^(## )?(Forarbejder|Praksis|Bemærkninger|Lovforarbejder|Lovbem\p{L}*|Forslag til [Ll]ov|Afgørelser|Domme|(Den )?[Jj]uridiske? vejledning|Styresignal|Begrundelse\s*$|Indstilling\s*$)/mu);
    let law = (end < 0 ? after : after.slice(0, end)).replace(/^## /gm, '').trim();
    // A line that only points to another question's law ("Se lovgrundlag under spørgsmål 1.", "Se i øvrigt under
    // spørgsmål 1.", "Der henvises i øvrigt til lovgrundlag, forarbejder og praksis i spørgsmål 1.") is replaced by
    // that question's law, unless this block already holds it. The whole block may be such a line.
    // Also "Se spørgsmål 1 og 2", "Se under spørgsmål nr. 1.", "Samme lovgrundlag som under spørgsmål 1.", a range "1-3".
    const POINTER = /^(?:Se|Der henvises|Samme lovgrundlag)\b[^\n]{0,90}?(?:spørgsmål|spm\.?)"?\s*(?:nr\.\s*)?(\d+(?:\s*(?:[-–,]|og)\s*\d+)*)"?\.?$/gim;
    // The number can also come first: "Der henvises til det under 1 spørgsmål angivne lovgrundlag."
    const POINTER2 = /^(?:Se|Der henvises)\b[^\n]{0,60}?\bunder\s+(\d+)\.?\s+spørgsmål\b[^\n]{0,40}$/gim;
    const refs = [...new Set([...law.matchAll(POINTER), ...law.matchAll(POINTER2)].flatMap((m) => covers(`Spørgsmål ${m[1]}`)))].filter((n) => n !== q);
    law = law.replace(POINTER, '').replace(POINTER2, '').replace(/\n{3,}/g, '\n\n').trim();
    for (const n of refs) {
      const other = depth < 3 ? lawFor(text, n, depth + 1) : '';
      if (other && !law.includes(other)) law = law ? `${law}\n\n${other}` : other;
    }
    if (/\p{L}/u.test(law) && !laws.some((l) => l.includes(law))) laws.push(law);
  }
  return laws.join('\n\n');
}

const items = fs.readFileSync(IN, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const stats = { items: items.length, withLaw: 0, none: 0, truncated: 0, leakWords: 0 };
const out = items.map((it) => {
  const stem = it.source_eli.replace(/^eli\//, '').replaceAll('/', '_');
  const t = fs.readFileSync(`${TEXT}/${stem}.txt`, 'utf8');
  const q = Number(it.id.match(/-(\d+)$/)[1]);
  // "(Skattestyrelsens fremhævelse)", "[...]" or "(Skattestyrelsens understregning)" marks the tax agency's own emphasis, a hint at what it found decisive.
  // Also a remark the agency put inside the law block: "(SKAT Jura bemærker: ...)".
  let law = lawFor(t, q).replace(/\s*[([](med )?(Skattestyrelsens?|SKATs?) (fremhævelse|fremhævning|understregning)(er)?\.?[)\]]\.?/g, '')
    .replace(/\s*\((SKAT|Skattestyrelsen)[^()\n]{0,40}bemærker:[^()]*\)/g, '');
  // Under 150 characters with neither a quotation mark nor "Stk.": a citation or a remark, with no statute wording.
  if (law.length < 150 && !/["“”„»«]|Stk\./.test(law)) law = '';
  if (!law) { stats.none++; return null; }
  if (law.length > MAX) { law = law.slice(0, MAX).replace(/\s+\S*$/, '') + ' …'; stats.truncated++; }
  if (STRICT && (LEAK.test(law) || /\b(Begrundelse|Indstilling|Praksis)\b/.test(law)
    || /\b(Se|Der henvises|Samme lovgrundlag)\b[^.]{0,90}(spørgsmål|spm\.?)\s*(nr\.\s*)?\d/i.test(law))) { stats.strictDropped = (stats.strictDropped || 0) + 1; return null; }
  if (LEAK.test(law)) stats.leakWords++;
  stats.withLaw++;
  return { ...it, rules: law };
});
// Items whose decision gives no law text for the question are left out of the "with law" set.
fs.writeFileSync(OUT, out.filter(Boolean).map((it) => JSON.stringify(it)).join('\n') + '\n');
console.log(JSON.stringify(stats));
console.log(`wrote ${OUT.replace(ROOT, '')}`);
