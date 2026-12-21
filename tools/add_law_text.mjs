// Add the statute text a binding answer cites to each automatic item, as its `rules`, for a "with law" test.
//
// In a binding answer, "Lovgrundlag, forarbejder og praksis" has one block per question ("## Spørgsmål N", or a
// block shared by several questions: "Spørgsmål 1 og 2", "1, 2 og 3", "1-3", "1a og 1b"). Inside it, the text after
// a "Lovgrundlag" line is the quoted law; it ends where "Forarbejder", "Praksis", "Bemærkninger" or the next block
// starts. Only that law text is kept: preparatory works and practice are left out, because practice summarises other
// rulings and their outcomes. Items whose decision has no such block are left out and counted.
//
// Law text longer than --max-chars is cut at the end. The cap was 8,000 characters until 2026-12-21; decisions list
// their statutes alphabetically, so that cap cut off the very section some questions name (6 of 198 test items).
// It is now 24,000, which keeps the named section in all of those.
//
// Test files, do not rebuild in place: items/auto_skat_v1_test_law.jsonl (91 items, 2026-12-20, cap 8,000; the scored
// runs of 2026-12-20 refer to it as committed) and items/auto_skat_v2_test_law.jsonl (198 = those 91 + 107 more
// post-July-2025 items, cap 8,000, never scored). items/auto_skat_v3_test_law.jsonl holds the same 198 questions with
// the law text rebuilt by this version of the tool.
//
//   node tools/add_law_text.mjs items/auto_skat_v1_test.jsonl --out items/auto_skat_v1_test_law.jsonl [--max-chars 24000]
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const IN = args.find((a) => a.endsWith('.jsonl') && args[args.indexOf(a) - 1] !== '--out');
const OUT = opt('--out', IN.replace(/\.jsonl$/, '_law.jsonl'));
const MAX = Number(opt('--max-chars', 24000));
const LEAK = /besvares med|besvares (bekræftende|benægtende)|Skatterådet|Skattestyrelsen|indstill|bekræfte[rs]?\b|nærværende/i;

// Question numbers a block heading covers: "Spørgsmål 2", "Spørgsmål 1 og 2", "Spørgsmål 1, 2 og 3", "Spørgsmål 1-3".
function covers(heading) {
  const m = heading.match(/^Spørgsmål\s+(.+)$/i);
  if (!m) return [];
  const nums = new Set();
  for (const part of m[1].split(/,|\bog\b/)) {
    const r = part.trim().match(/^(\d+)\s*[-–]\s*(\d+)$/);
    if (r) for (let k = +r[1]; k <= +r[2]; k++) nums.add(k);
    else { const n = part.trim().match(/^(\d+)/); if (n) nums.add(+n[1]); }
  }
  return [...nums];
}

function lawFor(text, q, depth = 0) {
  const start = text.search(/^(## )?Lovgrundlag, forarbejder og praksis/m);
  if (start < 0) return '';
  const part = text.slice(start);
  // Block headings are bold ("## Spørgsmål 2") in newer decisions and plain lines ("Spørgsmål 1 - 5") in older ones;
  // a plain line counts only when it is nothing but question numbers, so question text is not taken for a heading.
  const blocks = [...part.matchAll(/^(?:## (Spørgsmål[^\n]*)|(Spørgsmål\s+\d+[a-z]?(?:\s*(?:[-–,]|og)\s*\d+[a-z]?)*\s*:?))$/gm)]
    .map((m) => Object.assign(m, { 1: (m[1] || m[2]).replace(/:$/, '') }));
  // A question can be covered by a shared block ("Spørgsmål 1-5") and by one of its own ("Spørgsmål 2"); the law of
  // every covering block is kept, in the decision's order. (Until 2026-12-21 only the first block was used, which
  // left one test question without the section it names.)
  const laws = [];
  for (let b = 0; b < blocks.length; b++) {
    if (!covers(blocks[b][1]).includes(q)) continue;
    const body = part.slice(blocks[b].index + blocks[b][0].length, b + 1 < blocks.length ? blocks[b + 1].index : undefined);
    const lg = body.search(/^(## )?Lovgrundlag\s*$/m);
    if (lg < 0) continue;
    const after = body.slice(lg).replace(/^(## )?Lovgrundlag\s*\n/, '');
    const end = after.search(/^(## )?(Forarbejder|Praksis|Bemærkninger|Lovforarbejder|Lovbem\p{L}*|Forslag til [Ll]ov|Afgørelser|Domme|(Den )?[Jj]uridiske? vejledning|Styresignal)/mu);
    let law = (end < 0 ? after : after.slice(0, end)).replace(/^## /gm, '').trim();
    // A line that only points to another question's law ("Se lovgrundlag under spørgsmål 1.", "Se i øvrigt under
    // spørgsmål 1.", "Der henvises i øvrigt til lovgrundlag, forarbejder og praksis i spørgsmål 1.") is replaced by
    // that question's law, unless this block already holds it. The whole block may be such a line.
    const POINTER = /^(?:Se|Der henvises)\b[^\n]{0,90}?spørgsmål (\d+)\.?$/gim;
    const refs = [...new Set([...law.matchAll(POINTER)].map((m) => +m[1]))].filter((n) => n !== q);
    law = law.replace(POINTER, '').replace(/\n{3,}/g, '\n\n').trim();
    for (const n of refs) {
      const other = depth < 3 ? lawFor(text, n, depth + 1) : '';
      if (other && !law.includes(other)) law = law ? `${law}\n\n${other}` : other;
    }
    if (law && !laws.some((l) => l.includes(law))) laws.push(law);
  }
  return laws.join('\n\n');
}

const items = fs.readFileSync(IN, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const stats = { items: items.length, withLaw: 0, none: 0, truncated: 0, leakWords: 0 };
const out = items.map((it) => {
  const stem = it.source_eli.replace(/^eli\//, '').replaceAll('/', '_');
  const t = fs.readFileSync(`${ROOT}data/text/${stem}.txt`, 'utf8');
  const q = Number(it.id.match(/-(\d+)$/)[1]);
  // "(Skattestyrelsens fremhævelse)", "[...]" or "(Skattestyrelsens understregning)" marks the tax agency's own emphasis, a hint at what it found decisive.
  let law = lawFor(t, q).replace(/\s*[([]Skattestyrelsens (fremhævelse|fremhævning|understregning)(er)?\.?[)\]]\.?/g, '');
  if (!law) { stats.none++; return null; }
  if (law.length > MAX) { law = law.slice(0, MAX).replace(/\s+\S*$/, '') + ' …'; stats.truncated++; }
  if (LEAK.test(law)) stats.leakWords++;
  stats.withLaw++;
  return { ...it, rules: law };
});
// Items whose decision gives no law text for the question are left out of the "with law" set.
fs.writeFileSync(OUT, out.filter(Boolean).map((it) => JSON.stringify(it)).join('\n') + '\n');
console.log(JSON.stringify(stats));
console.log(`wrote ${OUT.replace(ROOT, '')}`);
