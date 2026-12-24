// Ask models every item through an OpenAI-compatible API (Prime Inference by default, or OpenRouter) and save every
// raw answer.
//
//   node tools/run_models.mjs --models anthropic/claude-opus-5.5,openai/gpt-6.2-sol [--provider prime|openrouter] \
//        [--run v0-2026-12-17] [--items items/pilot_v0.jsonl] [--concurrency 4] [--max-usd 25] [--dry]
//
// Model IDs are checked against the provider's public model list before anything is sent. The API key is read from
// the environment (PRIME_API_KEY or OPENROUTER_API_KEY) or from ~/.config/danish-legal-bench/<provider>.key, never
// from the command line. Cost per answer comes from the provider's reply where it gives one (OpenRouter), otherwise
// from its published per-token prices times the tokens used (Prime). Results go to results/<run>/<model>.jsonl, one line per item, failures included.
// Re-running the same command skips items already answered, so an interrupted run resumes. --dry prints the prompt
// of the first item and an input-token estimate, and sends nothing.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execSync } from 'node:child_process';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const MODELS = (opt('--models', '') || '').split(',').filter(Boolean);
const RUN = opt('--run', `v0-${new Date().toISOString().slice(0, 10)}`);
const ITEMS = opt('--items', `${ROOT}items/pilot_v0.jsonl`);
const CONC = Number(opt('--concurrency', 4));
const MAX_USD = Number(opt('--max-usd', 25));
const PROVIDERS = {
  prime: { base: 'https://api.pinference.ai/api/v1', env: 'PRIME_API_KEY' },
  openrouter: { base: 'https://openrouter.ai/api/v1', env: 'OPENROUTER_API_KEY' },
};
const PROVIDER = opt('--provider', 'prime');
if (!PROVIDERS[PROVIDER]) { console.error(`--provider must be one of ${Object.keys(PROVIDERS).join(', ')}`); process.exit(2); }
const API = PROVIDERS[PROVIDER];
const DRY = args.includes('--dry');
const MAX_TOKENS = Number(opt('--max-tokens', 16000));
const PROMPT_VERSION = 'p2';
const LIMIT = Number(opt('--limit', 0)); // ask only the first N items, for a cheap test
const RESULTS = opt('--results-dir', `${ROOT}results`);

const NO_FACTS = args.includes('--no-facts'); // question only: a probe for memorised outcomes and priors
// The system message names only what the item actually gives (p1 claimed rules even when an item had none).
const system = (it) => 'Du er en erfaren dansk jurist. '
  + (NO_FACTS ? 'Du får et spørgsmål fra en konkret sag. '
    : it.rules ? 'Du får de faktiske omstændigheder i en konkret sag og de regler, myndigheden anvendte. '
      : 'Du får de faktiske omstændigheder i en konkret sag. ')
  + 'Afgør spørgsmålet, som myndigheden afgjorde det.';
const prompt = (it) => [
  `Myndighed: ${it.authority}`,
  ...(NO_FACTS ? [] : ['', 'Sagens omstændigheder:', it.context]),
  ...(it.rules ? ['', 'Anvendte regler:', it.rules] : []),
  '', `Spørgsmål: ${it.question}`,
  '', 'Svar med Ja eller Nej. Du må gerne begrunde kort først, men afslut med en linje, der kun består af "Svar: Ja" eller "Svar: Nej".',
].join('\n');
// The last "Svar: Ja/Nej" wins; a bare Ja or Nej as the whole reply is accepted too.
function parse(text) {
  const m = [...(text || '').matchAll(/svar\**\s*:\s*\**\s*(ja|nej)\b/giu)];
  if (m.length) return m[m.length - 1][1].toLowerCase() === 'ja' ? 'Ja' : 'Nej';
  const t = (text || '').trim().replace(/[.!*"]/g, '').toLowerCase();
  return t === 'ja' ? 'Ja' : t === 'nej' ? 'Nej' : null;
}

const items = fs.readFileSync(ITEMS, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)).slice(0, LIMIT || undefined);
// --dump-prompts <file>: write every item's exact system and user message, for runners outside this script
// (tools/run_mimir.py), so local models see byte-for-byte the same prompt as the API models.
if (opt('--dump-prompts', '')) {
  fs.writeFileSync(opt('--dump-prompts'), items.map((it) => JSON.stringify({ id: it.id, key: it.options[it.answer], prompt: PROMPT_VERSION,
    system: system(it), user: prompt(it) })).join('\n') + '\n');
  console.log(`wrote ${items.length} prompts to ${opt('--dump-prompts')}`);
  process.exit(0);
}
if (DRY) {
  const chars = items.reduce((s, it) => s + system(it).length + prompt(it).length, 0);
  console.log(`--- system\n${system(items[0])}\n--- user (item ${items[0].id})\n${prompt(items[0])}\n---`);
  console.log(`${items.length} items, about ${Math.round(chars / 3.5 / 1000)}k input tokens per model (3.5 characters per token)`);
  process.exit(0);
}
if (!MODELS.length) { console.error('give --models a,b,c'); process.exit(2); }

// Per-token prices (USD per million tokens) from the provider's public model list; also catches mistyped IDs.
const catalog = new Map((await (await fetch(`${API.base}/models`)).json()).data.map((m) => {
  const pr = m.pricing || {};
  const inp = pr.input_usd_per_mtok ?? (pr.prompt !== undefined ? Number(pr.prompt) * 1e6 : null);
  const out = pr.output_usd_per_mtok ?? (pr.completion !== undefined ? Number(pr.completion) * 1e6 : null);
  return [m.id, { inp, out }];
}));
const unknown = MODELS.filter((m) => !catalog.has(m));
if (unknown.length) { console.error(`not in ${PROVIDER}'s model list: ${unknown.join(', ')}`); process.exitCode = 2; }
const inTok = unknown.length ? 0 : items.reduce((s, it) => s + system(it).length + prompt(it).length, 0) / 3.5;
let est = 0;
for (const m of unknown.length ? [] : MODELS) {
  const { inp, out } = catalog.get(m);
  const hi = (inTok * inp + items.length * 2000 * out) / 1e6; // assumes up to 2,000 written tokens per answer
  est += hi;
  console.log(`  ${m.padEnd(40)} $${inp}/M in, $${out}/M out, up to about $${hi.toFixed(2)}`);
}
if (!unknown.length) console.log(`estimate for ${MODELS.length} models: up to about $${est.toFixed(2)}; this run stops at --max-usd ${MAX_USD}`);

const keyFile = path.join(os.homedir(), '.config', 'danish-legal-bench', `${PROVIDER}.key`);
const KEY = process.env[API.env] || (fs.existsSync(keyFile) ? fs.readFileSync(keyFile, 'utf8').trim() : '');
if (unknown.length) { /* nothing sent */ }
else if (!KEY) { console.error(`no API key: set ${API.env} or create ${keyFile}`); process.exitCode = 2; }
else await main();

async function main() {
let commit = 'unknown';
try { commit = execSync('git rev-parse --short HEAD', { cwd: ROOT }).toString().trim(); } catch {}

let spent = 0;
async function ask(model, it) {
  const body = {
    model, max_tokens: MAX_TOKENS, ...(PROVIDER === 'openrouter' ? { usage: { include: true } } : {}),
    messages: [{ role: 'system', content: system(it) }, { role: 'user', content: prompt(it) }],
  };
  const t0 = Date.now();
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      const r = await fetch(`${API.base}/chat/completions`, {
        method: 'POST', headers: { Authorization: `Bearer ${KEY}`, 'Content-Type': 'application/json', 'X-Title': 'danish-legal-bench' },
        body: JSON.stringify(body),
      });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || j.error) {
        const msg = j.error?.message || `HTTP ${r.status}`;
        if ((r.status === 429 || r.status >= 500) && attempt < 4) { await new Promise((s) => setTimeout(s, 5000 * attempt)); continue; }
        return { error: msg, seconds: (Date.now() - t0) / 1000 };
      }
      const text = j.choices?.[0]?.message?.content ?? '';
      const price = catalog.get(model);
      const priced = j.usage && price.inp !== null ? ((j.usage.prompt_tokens || 0) * price.inp + (j.usage.completion_tokens || 0) * price.out) / 1e6 : null;
      const cost = j.usage?.cost ?? priced;
      if (cost) spent += cost;
      return { text, answer: parse(text), finish: j.choices?.[0]?.finish_reason, api: PROVIDER, provider: j.provider, served_model: j.model,
        usage: j.usage, cost, cost_source: j.usage?.cost !== undefined ? 'provider' : 'list price x tokens', seconds: (Date.now() - t0) / 1000 };
    } catch (e) {
      if (attempt < 4) { await new Promise((s) => setTimeout(s, 5000 * attempt)); continue; }
      return { error: String(e), seconds: (Date.now() - t0) / 1000 };
    }
  }
}

const dir = path.join(RESULTS, RUN);
fs.mkdirSync(dir, { recursive: true });
for (const model of MODELS) {
  const file = path.join(dir, `${model.replaceAll('/', '__')}.jsonl`);
  const earlier = fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : [];
  const done = new Set(earlier.filter((r) => !r.error).map((r) => r.id));
  spent += earlier.reduce((t, r) => t + (r.cost || 0), 0);  // the spend cap counts what this file already cost, so a resumed run cannot pass it
  const todo = items.filter((it) => !done.has(it.id));
  console.log(`${model}: ${todo.length} to ask (${done.size} already answered)`);
  let next = 0, right = 0, n = 0;
  await Promise.all(Array.from({ length: CONC }, async () => {
    while (next < todo.length) {
      if (spent >= MAX_USD) return;
      const it = todo[next++];
      const res = await ask(model, it);
      const key = it.options[it.answer];
      const row = { id: it.id, model, run: RUN, prompt: PROMPT_VERSION, commit, at: new Date().toISOString(), key, ...res,
        correct: res.answer ? res.answer === key : null };
      fs.appendFileSync(file, JSON.stringify(row) + '\n');
      n++; if (row.correct) right++;
      process.stdout.write(`  ${it.id.padEnd(24)} ${(res.error ? 'ERROR ' + res.error.slice(0, 60) : `${res.answer ?? 'unparsed'} (key ${key})`)}\n`);
    }
  }));
  console.log(`  ${model}: ${right}/${n} right this session; spent so far $${spent.toFixed(2)}`);
  if (spent >= MAX_USD) { console.log(`stopped: spent $${spent.toFixed(2)}, over --max-usd ${MAX_USD}`); break; }
}
}
