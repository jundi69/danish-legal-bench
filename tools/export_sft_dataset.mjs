// Write the supervised training items as chat rows for train/sft.py (a `messages` column; loss on the assistant turn).
// The system and user messages are the exact p2 evaluation prompt (from `run_models.mjs --dump-prompts`); the
// assistant message is the agency's reasoning followed by "Svar: Ja" or "Svar: Nej".
//
//   node tools/run_models.mjs --items items/auto_skat_v4_sft_train.jsonl --dump-prompts p2_train.jsonl
//   node tools/export_sft_dataset.mjs items/auto_skat_v4_sft_train.jsonl p2_train.jsonl train/skat-sft-v4/train.jsonl
import fs from 'node:fs';

const [ITEMS, PROMPTS, OUT] = process.argv.slice(2);
const read = (f) => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const prompts = new Map(read(PROMPTS).map((p) => [p.id, p]));
const rows = read(ITEMS).map((it) => {
  const p = prompts.get(it.id);
  if (!p || p.prompt !== 'p2' || p.key !== it.options[it.answer]) throw new Error(`prompt mismatch for ${it.id}`);
  return { id: it.id, messages: [
    { role: 'system', content: p.system },
    { role: 'user', content: p.user },
    { role: 'assistant', content: `${it.reasoning}\nSvar: ${p.key}` },
  ] };
});
fs.writeFileSync(OUT, rows.map((r) => JSON.stringify(r)).join('\n') + '\n');
const chars = rows.reduce((s, r) => s + r.messages.reduce((t, m) => t + m.content.length, 0), 0);
console.log(`${rows.length} rows -> ${OUT}; about ${(chars / 3.5 / 1e6).toFixed(2)}M tokens at 3.5 characters per token`);
