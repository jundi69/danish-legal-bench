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
//   - the reasoning leans on another question's reasoning or answer (see the code), or is longer than --max-chars, or the whole row (facts, law, question, target) is longer than --max-row-chars,
//   - --exclude-near is given and the item's question is near-identical (word Jaccard >= 0.75, the same test as
//     build_auto_items --balanced) to a question there, or its facts are identical: keeps test questions out of training.
//   - the council did more than adopt the agency's recommendation and reasoning (its own reasoning, a reservation or a
//     remark), or the same reasoning block was already used for another question of the decision.
// The part of a reasoning that answers the applicant's hearing reply is cut off, because the prompt does not contain it.
// (Leaning on another question, the hearing-reply cut and dropping over-long targets were added after an independent
// review on 2026-12-21. Decisions before mid-2018 call the agency SKAT ("SKATs indstilling og begrundelse"), and
// decisions of 2017-2020 put the recommended answer in typographic quotes; both are read since 2026-12-21.)
//
//   node tools/add_reasoning.mjs items/auto_skat_v4_train_law.jsonl --out items/auto_skat_v4_train_sft.jsonl \
//        [--exclude-near items/auto_skat_v1_test.jsonl,items/auto_skat_v4_test_law.jsonl] [--max-chars 24000] [--max-row-chars 49000] [--raw]
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const VALUED = new Set(['--text-dir', '--out', '--exclude-near', '--max-chars', '--max-row-chars']);
const IN = args.find((a, i) => !a.startsWith('--') && !VALUED.has(args[i - 1]));
const OUT = opt('--out', IN.replace(/\.jsonl$/, '_sft.jsonl'));
const NEAR = opt('--exclude-near', '');
const TEXT = opt('--text-dir', `${ROOT}data/text`);
const MAX = Number(opt('--max-chars', 24000));
const MAX_ROW = Number(opt('--max-row-chars', 49000)); // about 19,600 tokens at 2.5 characters per token; the training config's seq_len is 20,480
const RAW = args.includes('--raw'); // the reasoning block as published, with none of the target rules: for checks, not for training
const read = (f) => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));

// Same question-number parsing and block headings as tools/add_law_text.mjs.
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
const HEAD = /^(?:## (Spørgsmål[^\n]*)|(Spørgsmål\s+\d+[a-z]?(?:\s*(?:,\s*og|[-–,+&]|og|samt)\s*(?:[Ss]pørgsmål\s+)?\d+[a-z]?)*\s*[.:]?))$/gm;

function reasoningFor(text, q) {
  const start = text.search(/^(## )?(Skattestyrelsens|SKATs|SKATS|SKAT's|Skatteministeriets) indstilling og begrundelse/m);
  if (start < 0) return null;
  const endAll = text.slice(start).search(/^(## )?(Lovgrundlag, forarbejder og praksis|Skatterådets afgørelse)/m);
  const part = text.slice(start, endAll < 0 ? undefined : start + endAll);
  const blocks = [...part.matchAll(HEAD)];
  // A decision with a single question often has no question heading here: the section is then that question's block,
  // provided it holds exactly one "Begrundelse" and one "Indstilling" line and recommends one answer (so a section
  // that reasons about several questions without headings is never taken for one question's reasoning).
  const whole = q === 1 && !blocks.length && (part.match(/^(## )?Begrundelse\s*$/gm) || []).length === 1 && (part.match(/^(## )?Indstilling\s*$/gm) || []).length === 1
    && (part.slice(part.search(/^(## )?Indstilling\s*$/m)).match(/besvares med/gi) || []).length === 1;
  for (let b = 0; b < (whole ? 1 : blocks.length); b++) {
    if (!whole && !covers((blocks[b][1] || blocks[b][2]).replace(/[.:]$/, '')).includes(q)) continue;
    const body = whole ? part : part.slice(blocks[b].index + blocks[b][0].length, b + 1 < blocks.length ? blocks[b + 1].index : undefined);
    const bg = body.search(/^(## )?Begrundelse\s*$/m);
    const ind = body.search(/^(## )?Indstilling\s*$/m);
    if (bg < 0 || ind < bg) return null;
    const reasoning = body.slice(bg, ind).replace(/^(## )?Begrundelse\s*\n/, '').replace(/^## /gm, '').trim();
    const rec = body.slice(ind).match(new RegExp(`spørgsmål\\s+[^.\\n]*?\\b${q}\\b[^.\\n]*?besvares med\\s+(?:et\\s+)?["“”„»«'’‘]*(Ja|Nej)\\b`, 'i'))
      || body.slice(ind).match(/besvares med\s+(?:et\s+)?["“”„»«'’‘]*(Ja|Nej)\b/i);
    return { reasoning, recommended: rec ? rec[1][0].toUpperCase() + rec[1].slice(1).toLowerCase() : null };
  }
  return null;
}

const words = (s) => new Set(s.toLowerCase().match(/\p{L}{3,}/gu) || []);
const jaccard = (a, b) => { let n = 0; for (const w of a) if (b.has(w)) n++; return n / (a.size + b.size - n || 1); };
const near = NEAR ? NEAR.split(',').flatMap(read).map((it) => ({ w: words(it.question), context: it.context })) : [];

const stats = { items: 0, kept: 0, noReasoning: 0, noRecommendation: 0, disagrees: 0, nearTest: 0, pointerResolved: 0, pointerDropped: 0, unseenAmounts: 0, hearingCut: 0, hearingDropped: 0, leansOnOther: 0, tooLong: 0 };
// "nr." is matched before the sentence boundary so that "spørgsmål nr. 1" is seen as one reference.
const POINTER = /(henvis|se (begrundelsen|besvarelsen|ovenfor|under))(?:[^.]|nr\.)*spørgsmål\s*(nr\.\s*)?(\d+)/i;
const BILL = /(høringsskema|lovforslag|\blov nr\.|\bL ?\d+|betænkning|minister|Folketing|Danske Advokater|FSR|Dansk Erhverv|Dansk Industri|SEGES|CEPOS)/;
const CONCLUDES = /(opfattelse|således|derfor|på (denne|den) baggrund|herefter|kan (ikke )?(bekræfte|anses)|finder|anses|opfyldt|sammenfattende|samlet)/i;
const OUTSIDE =/(udvalg|lovforslag|L ?\d+ ?[A-Z]?[ ,)-]|betænkning|Folketing|Domstolen|FSR|SAU|alm\. del|ministerens)/;
const AMOUNT = /\b\d{1,3}(?:\.\d{3})+(?:,\d+)?(?=\s*(?:kr|mio|mia))/g;
// The council's section normally says only that it adopts the agency's recommendation and reasoning. When it adds
// its own reasoning, a reservation or a remark, or does not open with an adoption at all, the agency's reasoning is
// not what decided the case. An empty or missing section cannot be judged and is kept.
// The first word and the verb are matched loosely: the sources have "Skatetrådet", "tiltråde" and a stray "¬".
const ADOPTS = /^\P{L}*(Spørgsmål [\d ,og-]+\s+)?\p{L}+ (tiltr\p{L}+|har tiltrådt|kan tiltræde|bekræfter|stadfæster)\b[^.]*(indstilling|begrundelse|afgørelse)/u;
const OWN = /(ikke (at )?tiltræde|tiltræder ikke|men med|med (nedenstående|følgende) begrundelse|forbehold|bemærk|finder (dog|imidlertid|ikke)|dog med|præcisering|traf beslutning|idet der lægges vægt|forudsætter|mener, at|tager imidlertid|besvarer spørgsmål|ikke enig|har alene taget stilling)/i;
function councilOwnReasoning(text) {
  const s = text.search(/^(## )?Skatterådets afgørelse( og begrundelse)?\s*$/m);
  if (s < 0) return false;
  const body = text.slice(s).split('\n').slice(1).join('\n').split(/^## |^Lovgrundlag, forarbejder og praksis/m)[0].replace(/\s+/g, ' ').trim();
  if (!body) return false;
  return !ADOPTS.test(body) || OWN.test(body.slice(0, 400));
}
const out = [];
const targets = new Map(); // decision -> the 5-word runs of each target kept from it
const runs5 = (t) => { const w = t.toLowerCase().match(/\p{L}+|\d+/gu) || [], r = new Set(); for (let i = 0; i + 5 <= w.length; i++) r.add(w.slice(i, i + 5).join(' ')); return r; };
const share = (a, b) => { if (!a.size) return 0; let n = 0; for (const x of a) if (b.has(x)) n++; return n / a.size; };
for (const it of read(IN)) {
  stats.items++;
  const w = words(it.question);
  if (near.some((t) => t.context === it.context || jaccard(t.w, w) >= 0.75)) { stats.nearTest++; continue; }
  const stem = it.source_eli.replace(/^eli\//, '').replaceAll('/', '_');
  const text = fs.readFileSync(`${TEXT}/${stem}.txt`, 'utf8');
  const r = reasoningFor(text, Number(it.id.match(/-(\d+)$/)[1]));
  if (!r || !r.reasoning) { stats.noReasoning++; continue; }
  if (RAW) { out.push({ ...it, reasoning: r.reasoning, recommended: r.recommended }); stats.kept++; continue; }
  const ptr = r.reasoning.length < 400 && r.reasoning.match(POINTER);
  if (ptr) {
    const other = reasoningFor(text, Number(ptr[4]));
    // Only when that question was recommended the same way, else the target would argue the opposite outcome.
    if (!other || !other.reasoning || other.reasoning.length < 400 || other.recommended !== it.options[it.answer]) { stats.pointerDropped++; continue; }
    const own = r.reasoning.split(/(?<=\.)(?<!nr\.)\s+/).filter((x) => !POINTER.test(x)).join(' ').trim(); // keep this question's own sentences
    r.reasoning = own ? `${other.reasoning}\n${own}` : other.reasoning; stats.pointerResolved++;
  }
  const given = it.context + '\n' + (it.rules || '');
  if (new Set((r.reasoning.match(AMOUNT) || []).filter((a) => !given.includes(a))).size >= 3) { stats.unseenAmounts++; continue; }
  if (councilOwnReasoning(text)) { stats.councilOwnReasoning = (stats.councilOwnReasoning || 0) + 1; continue; }
  if (!r.recommended) { stats.noRecommendation++; continue; }
  if (r.recommended !== it.options[it.answer]) { stats.disagrees++; continue; }
  let reasoning = r.reasoning;
  // The part that answers the applicant's hearing reply (høringssvar) discusses text the prompt does not contain, and
  // it comes almost only with a Nej (52 of the 56 such targets in the first build). It is cut from its first line on.
  // Hearing replies to a bill ("Danske Advokaters høringssvar til L 84") are legislative history and stay. The item
  // is dropped instead when the agency says it changed its view after the hearing, when less than half is left, or
  // when what is left no longer ends in a conclusion (the hearing brought new facts and the conclusion came after).
  const hearing = [...reasoning.matchAll(/^[^\n]*høringssvar[^\n]*$/gim)].find((m) => !BILL.test(m[0]));
  if (hearing) {
    const kept = reasoning.slice(0, hearing.index).trim(), removed = reasoning.slice(hearing.index);
    const changed = (removed.match(/[^.\n]*\b(ændret|ændre[rt]?|tilrette[rt]|justere[rt])\b[^.\n]*/gi) || [])
      .some((s) => /(opfattelse|indstilling|begrundelse|vurdering)/i.test(s) && !/\b(ikke|ingen|ej)\b/i.test(s));
    if (changed || kept.length < 0.5 * reasoning.length || !CONCLUDES.test(kept.slice(-500))) { stats.hearingDropped++; continue; }
    reasoning = kept; stats.hearingCut++;
  }
  // A target that leans on another question's reasoning or answer, which the prompt does not contain, is dropped: it
  // opens with a reference to another question, or little is left once the sentences that refer to one are removed.
  // Question numbers of parliamentary committees and courts ("Skatteudvalgets spørgsmål 16") do not count.
  const q = Number(it.id.match(/-(\d+)$/)[1]);
  const refersElsewhere = (s) => [...s.matchAll(/spørgsmål\s+(?:nr\.\s*)?(\d+)/gi)]
    .filter((m) => Number(m[1]) !== q && !OUTSIDE.test(s.slice(Math.max(0, m.index - 70), m.index)));
  const refs = ptr ? [] : refersElsewhere(reasoning);
  const ownText = reasoning.split(/(?<=[.!?:])\s+|\n+/).filter((s) => !refersElsewhere(s).length).join(' ').length;
  if (refs.length && (refs[0].index < 250 || ownText < 800 || ownText < 0.5 * reasoning.length)) { stats.leansOnOther++; continue; }
  if (reasoning.length < 200) { stats.noReasoning++; continue; }
  // Over --max-chars: dropped. (Until 2026-12-21 the middle was cut out, which spliced unrelated passages together
  // and in some targets removed the conclusion.)
  if (reasoning.length > MAX || given.length + it.question.length + reasoning.length > MAX_ROW) { stats.tooLong++; continue; }
  // One reasoning block shared by several questions of a decision ("Spørgsmål 1 og 2") gives one row, the first.
  // The same holds for a target that is almost the first one again (90% of either one's 5-word runs are in the
  // other): a question answered by pointing to an earlier question, or a block repeated with a few words changed.
  const mine = runs5(reasoning), seen = targets.get(it.source_eli) || [];
  if (seen.some((r) => share(mine, r) >= 0.9 || share(r, mine) >= 0.9)) { stats.sharedTarget = (stats.sharedTarget || 0) + 1; continue; }
  targets.set(it.source_eli, [...seen, mine]);
  out.push({ ...it, reasoning });
  stats.kept++;
}
fs.writeFileSync(OUT, out.map((it) => JSON.stringify(it)).join('\n') + '\n');
const byKey = {}; for (const it of out) byKey[it.options[it.answer]] = (byKey[it.options[it.answer]] || 0) + 1;
console.log(JSON.stringify({ ...stats, byKey, decisions: new Set(out.map((it) => it.source_eli)).size }));
