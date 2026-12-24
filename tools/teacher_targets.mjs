// Ask a stronger model (the teacher) to write a short reasoning for training questions whose answer is known.
// The texts are candidates for training targets; the answer line of a kept target is always the authority's own.
//
//   node tools/teacher_targets.mjs --style blind|rewrite|rewrite2 --model openai/gpt-6.1-sol --sample 20 [--seed 12345] \
//        [--items items/auto_skat_v6_sft_train.jsonl] [--run teacher-pilot-2026-12-23] [--max-usd 1] [--dry] \
//        [--ids id1,id2 | --ids-file FILE] [--tag try2] [--concurrency 1] [--max-tokens 3000] [--words 150]
//
// blind:   the teacher sees what the student sees (authority, facts, rules, question) and answers by itself.
//          A text whose answer differs from the key is not usable as a target.
// rewrite: the teacher also sees the agency's own reasoning and answer, and writes a short reasoning that leads to
//          that answer using only the facts and rules. Its first line says whether that was possible
//          ("Dækning: fuld") or whether the agency leaned on something outside them ("Dækning: delvis").
// rewrite2: as rewrite, stricter after the first pilot: no reservations, and no terms that stand only in the
//          agency's reasoning. The first pilot's rewrites had both.
// --ids restricts the sample to those ids (for another try at questions a blind teacher missed) and --tag names
// the output file <style>-<tag>__<model>.jsonl, so every try keeps its own file.
//
// --sample N draws N items, half Ja and half Nej, with a seeded shuffle of the items sorted by id, so both styles
// get the same questions. --sample all takes every item. --max-usd counts what the output file already cost. Model ID, price check, key handling and cost are as in run_models.mjs (Prime Inference).
// Results: results/<run>/<style>__<model>.jsonl, one line per item with the exact messages sent, failures included.
// --dry prints the first item's messages and a cost estimate, and sends nothing.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { execSync } from 'node:child_process';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const STYLE = opt('--style', '');
const MODEL = opt('--model', '');
const ITEMS = opt('--items', `${ROOT}items/auto_skat_v6_sft_train.jsonl`);
const ALL = opt('--sample', '') === 'all';  // every item, no balancing
const SAMPLE = ALL ? 0 : Number(opt('--sample', 20));
const SEED = Number(opt('--seed', 12345));
const RUN = opt('--run', `teacher-pilot-${new Date().toISOString().slice(0, 10)}`);
const MAX_USD = Number(opt('--max-usd', 1));
const MAX_TOKENS = Number(opt('--max-tokens', 3000));
const WORDS = Number(opt('--words', 150));
const DRY = args.includes('--dry');
const BASE = 'https://api.pinference.ai/api/v1';
const IDS = (opt('--ids-file', '') ? fs.readFileSync(opt('--ids-file'), 'utf8') : opt('--ids', '') || '').split(/[\s,]+/).filter(Boolean);
const TAG = opt('--tag', '');
if (!['blind', 'rewrite', 'rewrite2'].includes(STYLE) || !MODEL) { console.error('give --style blind|rewrite|rewrite2 and --model'); process.exit(2); }

const key = (it) => it.options[it.answer];
const caseText = (it) => [`Myndighed: ${it.authority}`, '', 'Sagens omstændigheder:', it.context,
  ...(it.rules ? ['', 'Anvendte regler:', it.rules] : []), '', `Spørgsmål: ${it.question}`].join('\n');
const ONLY_GIVEN = 'Henvis ikke til afgørelser, vejledninger, forarbejder eller andre kilder, som ikke står dér';
const messages = {
  blind: (it) => [
    { role: 'system', content: 'Du er en erfaren dansk jurist. Du får de faktiske omstændigheder i en konkret sag og de regler, myndigheden anvendte. Afgør spørgsmålet, som myndigheden afgjorde det.' },
    { role: 'user', content: `${caseText(it)}\n\nSkriv en kort begrundelse på højst ${WORDS} ord. Krav:\n`
      + `- Brug kun oplysninger, der står under "Sagens omstændigheder" og "Anvendte regler". ${ONLY_GIVEN}.\n`
      + '- Sidste linje skal kun bestå af "Svar: Ja" eller "Svar: Nej".' },
  ],
  rewrite: (it) => [
    { role: 'system', content: 'Du er en erfaren dansk jurist. Du får en konkret sag, de regler myndigheden anvendte, myndighedens egen begrundelse og myndighedens svar. Du skal skrive en kort begrundelse, der fører til det svar.' },
    { role: 'user', content: `${caseText(it)}\n\nMyndighedens begrundelse:\n${it.reasoning}\n\nMyndighedens svar: ${key(it)}\n\n`
      + `Skriv en kort begrundelse på højst ${WORDS} ord, der fører til myndighedens svar. Krav:\n`
      + `- Brug kun oplysninger, der står under "Sagens omstændigheder" og "Anvendte regler". ${ONLY_GIVEN}, heller ikke selv om myndighedens begrundelse gør det.\n`
      + '- Skriv som din egen vurdering af sagen, ikke som et referat. Nævn ikke, at du har set myndighedens begrundelse eller svar.\n'
      + '- Første linje skal være "Dækning: fuld", hvis svaret kan begrundes alene ud fra omstændighederne og reglerne ovenfor, eller "Dækning: delvis", hvis myndighedens begrundelse bygger på noget, som ikke står dér.\n'
      + '- Sidste linje skal kun bestå af "Svar: Ja" eller "Svar: Nej".' },
  ],
};
messages.rewrite2 = (it) => {
  const [sys, user] = messages.rewrite(it);
  return [sys, { role: 'user', content: user.content.replace('- Sidste linje skal kun bestå af',
    '- Brug kun begreber og betegnelser, som står under "Sagens omstændigheder" eller "Anvendte regler". Overtag ikke betegnelser, kriterier eller navne, som kun står i myndighedens begrundelse.\n'
    + '- Skriv uden forbehold. Skriv ikke, at noget "ikke er oplyst", og gør ikke svaret betinget af forudsætninger. Hvis det afgørende led ikke kan udledes af omstændighederne og reglerne, så skriv "Dækning: delvis" i første linje og begrund så langt, som omstændighederne og reglerne rækker.\n'
    + '- Sidste linje skal kun bestå af') }];
};
const build = messages[STYLE];
function parse(text) {
  const m = [...(text || '').matchAll(/svar\**\s*:\s*\**\s*(ja|nej)\b/giu)];
  return m.length ? (m[m.length - 1][1].toLowerCase() === 'ja' ? 'Ja' : 'Nej') : null;
}
const coverage = (text) => ((text || '').match(/d[æa]kning\**\s*:\s*\**\s*(fuld|delvis)/iu) || [])[1]?.toLowerCase() ?? null;

// Seeded sample, half Ja and half Nej.
let s = SEED >>> 0;
const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
const all = fs.readFileSync(ITEMS, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)).sort((a, b) => (a.id < b.id ? -1 : 1));
const shuffled = all.slice();
for (let i = shuffled.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]]; }
const half = Math.floor(SAMPLE / 2);
const count = (k) => all.filter((it) => key(it) === k).length;
if (!ALL && (SAMPLE - half > count('Ja') || half > count('Nej'))) { console.error(`--sample ${SAMPLE} needs ${SAMPLE - half} Ja and ${half} Nej; the file has ${count('Ja')} and ${count('Nej')}. Use --sample all for every item.`); process.exit(2); }
const items = (ALL ? all : [...shuffled.filter((it) => key(it) === 'Ja').slice(0, SAMPLE - half), ...shuffled.filter((it) => key(it) === 'Nej').slice(0, half)])
  .sort((a, b) => (a.id < b.id ? -1 : 1)).filter((it) => !IDS.length || IDS.includes(it.id));

const catalog = new Map((await (await fetch(`${BASE}/models`)).json()).data.map((m) => [m.id, m.pricing || {}]));
if (!catalog.has(MODEL)) { console.error(`not in the provider's model list: ${MODEL}`); process.exit(2); }
const pr = catalog.get(MODEL);
const inp = pr.input_usd_per_mtok ?? (pr.prompt !== undefined ? Number(pr.prompt) * 1e6 : null);
const out = pr.output_usd_per_mtok ?? (pr.completion !== undefined ? Number(pr.completion) * 1e6 : null);
const chars = items.reduce((t, it) => t + build(it).reduce((u, m) => u + m.content.length, 0), 0);
const est = (chars / 3 * inp + items.length * MAX_TOKENS * out) / 1e6;  // 3 characters per token and every answer at the limit
console.log(`${STYLE}, ${MODEL}: ${items.length} items (${items.filter((it) => key(it) === 'Ja').length} Ja), seed ${SEED}; $${inp}/M in, $${out}/M out; `
  + `about ${Math.round(chars / 3 / 1000)}k input tokens; at most about $${est.toFixed(2)} if every answer used all ${MAX_TOKENS} tokens; stops at --max-usd ${MAX_USD}`);
if (DRY) {
  for (const m of build(items[0])) console.log(`--- ${m.role} (item ${items[0].id})\n${m.content.length > 2600 ? m.content.slice(0, 900) + '\n[...]\n' + m.content.slice(-1500) : m.content}`);
  process.exit(0);
}

const keyFile = path.join(os.homedir(), '.config', 'danish-legal-bench', 'prime.key');
const KEY = process.env.PRIME_API_KEY || (fs.existsSync(keyFile) ? fs.readFileSync(keyFile, 'utf8').trim() : '');
if (!KEY) { console.error(`no API key: set PRIME_API_KEY or create ${keyFile}`); process.exit(2); }
let commit = 'unknown';
try { commit = execSync('git rev-parse --short HEAD', { cwd: ROOT }).toString().trim(); } catch {}
const scriptSha = crypto.createHash('sha256').update(fs.readFileSync(new URL(import.meta.url))).digest('hex');
const dir = path.join(ROOT, 'results', RUN);
fs.mkdirSync(dir, { recursive: true });
const file = path.join(dir, `${STYLE}${TAG ? '-' + TAG : ''}__${MODEL.replaceAll('/', '__')}.jsonl`);
const earlier = fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : [];
const done = new Set(earlier.filter((r) => !r.error).map((r) => r.id));
// --max-usd covers the whole file, earlier sessions included, so a resumed run cannot pass it.
let spent = earlier.reduce((t, r) => t + (r.cost || 0), 0), n = 0, right = 0;
if (spent) console.log(`already spent on this file: $${spent.toFixed(3)}`);
const CONC = Number(opt('--concurrency', 1));  // questions in flight at once; the cap can then be passed by that many calls
const queue = items.filter((x) => !done.has(x.id));
let stopped = false;
async function one(it) {
  const msgs = build(it), t0 = Date.now();
  let res;
  for (let attempt = 1; attempt <= 4 && !res; attempt++) {
    try {
      const r = await fetch(`${BASE}/chat/completions`, { method: 'POST',
        headers: { Authorization: `Bearer ${KEY}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: MODEL, max_tokens: MAX_TOKENS, messages: msgs }) });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || j.error) {
        if ((r.status === 429 || r.status >= 500) && attempt < 4) { await new Promise((w) => setTimeout(w, 5000 * attempt)); continue; }
        res = { error: j.error?.message || `HTTP ${r.status}` };
      } else {
        const text = j.choices?.[0]?.message?.content ?? '';
        const priced = j.usage && inp !== null ? ((j.usage.prompt_tokens || 0) * inp + (j.usage.completion_tokens || 0) * out) / 1e6 : null;
        const cost = j.usage?.cost ?? priced;
        if (cost) spent += cost;
        res = { text, answer: parse(text), coverage: coverage(text), finish: j.choices?.[0]?.finish_reason, served_model: j.model, usage: j.usage, cost,
          cost_source: j.usage?.cost !== undefined ? 'provider' : 'list price x tokens' };
      }
    } catch (e) {
      if (attempt < 4) { await new Promise((w) => setTimeout(w, 5000 * attempt)); continue; }
      res = { error: String(e) };
    }
  }
  const row = { id: it.id, style: STYLE, tag: TAG || null, model: MODEL, run: RUN, commit, script_sha256: scriptSha, seed: SEED, at: new Date().toISOString(), key: key(it),
    messages: msgs, ...res, seconds: (Date.now() - t0) / 1000, correct: res.answer ? res.answer === key(it) : null };
  fs.appendFileSync(file, JSON.stringify(row) + '\n');
  n++; if (row.correct) right++;
  console.log(`  ${it.id.padEnd(28)} ${res.error ? 'ERROR ' + res.error.slice(0, 80) : `${res.answer ?? 'no answer line'} (key ${key(it)})${res.coverage ? ', dækning ' + res.coverage : ''}, ${res.usage?.completion_tokens ?? '?'} tokens written`}`);
}
async function worker() {
  while (queue.length && !stopped) {
    if (spent >= MAX_USD) { console.log(`stopped: spent $${spent.toFixed(2)}, at --max-usd ${MAX_USD}`); stopped = true; break; }
    await one(queue.shift());
  }
}
await Promise.all(Array.from({ length: CONC }, worker));
console.log(`${STYLE}: ${right} of ${n} with the key's answer this session; spent $${spent.toFixed(3)} -> ${file}`);
