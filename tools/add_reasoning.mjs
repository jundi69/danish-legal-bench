// Add the tax agency's published reasoning for each question to automatic items, as a supervised training target.
//
// In a binding answer, "Skattestyrelsens indstilling og begrundelse" has one block per question ("Spørgsmål N",
// bold or plain), with the question restated, then "Begrundelse" (the reasoning), then "Indstilling" ("Skattestyrelsen
// indstiller, at spørgsmål N besvares med "Ja""). The reasoning is kept as `reasoning`. Items are dropped when:
//   - no reasoning block is found for the question,
//   - the recommended answer is missing or differs from the council's answer (the key), so a target never argues
//     for the wrong outcome,
//   - the reasoning only points to another question's reasoning and that cannot be resolved (a short pointer such as
//     "Se begrundelsen under spørgsmål 1" is replaced by question 1's reasoning plus its own remaining sentences, if question 1 was
//     recommended the same way),
//   - the reasoning states three or more distinct amounts ("1.250.000 kr.") found in neither the facts nor the law: the target
//     would teach asserting facts the prompt does not give,
//   - --exclude-near is given and the item's question is near-identical (word Jaccard >= 0.75, the same test as
//     build_auto_items --balanced) to a question there, or its facts are identical: keeps test questions out of training.
//
//   node tools/add_reasoning.mjs items/auto_skat_v1_train_law.jsonl --out items/auto_skat_v1_train_sft.jsonl \
//        [--exclude-near items/auto_skat_v1_test.jsonl] [--max-chars 16000]
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const VALUED = new Set(['--out', '--exclude-near', '--max-chars']);
const IN = args.find((a, i) => !a.startsWith('--') && !VALUED.has(args[i - 1]));
const OUT = opt('--out', IN.replace(/\.jsonl$/, '_sft.jsonl'));
const NEAR = opt('--exclude-near', '');
const MAX = Number(opt('--max-chars', 16000));
const read = (f) => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));

// Same question-number parsing and block headings as tools/add_law_text.mjs.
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
const HEAD = /^(?:## (Spørgsmål[^\n]*)|(Spørgsmål\s+\d+[a-z]?(?:\s*(?:[-–,]|og)\s*\d+[a-z]?)*\s*:?))$/gm;

function reasoningFor(text, q) {
  const start = text.search(/^(## )?Skattestyrelsens indstilling og begrundelse/m);
  if (start < 0) return null;
  const endAll = text.slice(start).search(/^(## )?(Lovgrundlag, forarbejder og praksis|Skatterådets afgørelse)/m);
  const part = text.slice(start, endAll < 0 ? undefined : start + endAll);
  const blocks = [...part.matchAll(HEAD)];
  for (let b = 0; b < blocks.length; b++) {
    if (!covers((blocks[b][1] || blocks[b][2]).replace(/:$/, '')).includes(q)) continue;
    const body = part.slice(blocks[b].index + blocks[b][0].length, b + 1 < blocks.length ? blocks[b + 1].index : undefined);
    const bg = body.search(/^(## )?Begrundelse\s*$/m);
    const ind = body.search(/^(## )?Indstilling\s*$/m);
    if (bg < 0 || ind < bg) return null;
    const reasoning = body.slice(bg, ind).replace(/^(## )?Begrundelse\s*\n/, '').replace(/^## /gm, '').trim();
    const rec = body.slice(ind).match(new RegExp(`spørgsmål\\s+[^.\\n]*?\\b${q}\\b[^.\\n]*?besvares med\\s+"?(Ja|Nej)\\b`, 'i'))
      || body.slice(ind).match(/besvares med\s+"?(Ja|Nej)\b/i);
    return { reasoning, recommended: rec ? rec[1][0].toUpperCase() + rec[1].slice(1).toLowerCase() : null };
  }
  return null;
}

const words = (s) => new Set(s.toLowerCase().match(/\p{L}{3,}/gu) || []);
const jaccard = (a, b) => { let n = 0; for (const w of a) if (b.has(w)) n++; return n / (a.size + b.size - n || 1); };
const near = NEAR ? NEAR.split(',').flatMap(read).map((it) => ({ w: words(it.question), context: it.context })) : [];

const stats = { items: 0, kept: 0, noReasoning: 0, noRecommendation: 0, disagrees: 0, nearTest: 0, pointerResolved: 0, pointerDropped: 0, unseenAmounts: 0, truncated: 0 };
const POINTER = /(henvis|se (begrundelsen|besvarelsen|ovenfor|under))[^.]*spørgsmål\s*(nr\.\s*)?(\d+)/i;
const AMOUNT = /\b\d{1,3}(?:\.\d{3})+(?:,\d+)?(?=\s*(?:kr|mio|mia))/g;
const out = [];
for (const it of read(IN)) {
  stats.items++;
  const w = words(it.question);
  if (near.some((t) => t.context === it.context || jaccard(t.w, w) >= 0.75)) { stats.nearTest++; continue; }
  const stem = it.source_eli.replace(/^eli\//, '').replaceAll('/', '_');
  const text = fs.readFileSync(`${ROOT}data/text/${stem}.txt`, 'utf8');
  const r = reasoningFor(text, Number(it.id.match(/-(\d+)$/)[1]));
  if (!r || !r.reasoning) { stats.noReasoning++; continue; }
  const ptr = r.reasoning.length < 400 && r.reasoning.match(POINTER);
  if (ptr) {
    const other = reasoningFor(text, Number(ptr[4]));
    // Only when that question was recommended the same way, else the target would argue the opposite outcome.
    if (!other || !other.reasoning || other.reasoning.length < 400 || other.recommended !== it.options[it.answer]) { stats.pointerDropped++; continue; }
    const own = r.reasoning.split(/(?<=\.)\s+/).filter((x) => !POINTER.test(x)).join(' ').trim(); // keep this question's own sentences
    r.reasoning = own ? `${other.reasoning}\n${own}` : other.reasoning; stats.pointerResolved++;
  }
  const given = it.context + '\n' + (it.rules || '');
  if (new Set((r.reasoning.match(AMOUNT) || []).filter((a) => !given.includes(a))).size >= 3) { stats.unseenAmounts++; continue; }
  if (!r.recommended) { stats.noRecommendation++; continue; }
  if (r.recommended !== it.options[it.answer]) { stats.disagrees++; continue; }
  let reasoning = r.reasoning;
  // Over --max-chars: keep the opening (the issue) and the end (the conclusion), cut the middle at line breaks, no marker.
  if (reasoning.length > MAX) {
    const head = reasoning.slice(0, MAX * 0.4).replace(/\n[^\n]*$/, ''), tail = reasoning.slice(-MAX * 0.6).replace(/^[^\n]*\n/, '');
    reasoning = `${head}\n${tail}`; stats.truncated++;
  }
  out.push({ ...it, reasoning });
  stats.kept++;
}
fs.writeFileSync(OUT, out.map((it) => JSON.stringify(it)).join('\n') + '\n');
const byKey = {}; for (const it of out) byKey[it.options[it.answer]] = (byKey[it.options[it.answer]] || 0) + 1;
console.log(JSON.stringify({ ...stats, byKey, decisions: new Set(out.map((it) => it.source_eli)).size }));
