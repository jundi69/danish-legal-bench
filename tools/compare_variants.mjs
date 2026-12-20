// Compare runs of the same models on prompt variants of the same items (e.g. facts only, facts + law, question only).
// Every saved answer is parsed again with one parser, so runs made with older prompt versions are scored alike.
// Accuracy is reported on the items common to all given runs; an unparsed answer counts as wrong.
// A paired McNemar exact test compares each variant with the first run, per model.
//
//   node tools/compare_variants.mjs results/auto-v1-2026-12-20 results/auto-v1-law-2026-12-20 ... [--out file.json]
import fs from 'node:fs';
import path from 'node:path';

const args = process.argv.slice(2);
const OUT = args.includes('--out') ? args[args.indexOf('--out') + 1] : '';
const runs = args.filter((a, i) => !a.startsWith('--') && args[i - 1] !== '--out');
// Same parser as tools/run_models.mjs (p2).
function parse(text) {
  const m = [...(text || '').matchAll(/svar\**\s*:\s*\**\s*(ja|nej)\b/giu)];
  if (m.length) return m[m.length - 1][1].toLowerCase() === 'ja' ? 'Ja' : 'Nej';
  const t = (text || '').trim().replace(/[.!*"]/g, '').toLowerCase();
  return t === 'ja' ? 'Ja' : t === 'nej' ? 'Nej' : null;
}

const load = (dir) => Object.fromEntries(fs.readdirSync(dir).filter((f) => f.endsWith('.jsonl')).map((f) => {
  const rows = {};
  for (const l of fs.readFileSync(path.join(dir, f), 'utf8').split('\n').filter(Boolean)) { const r = JSON.parse(l); rows[r.id] = r; }
  return [f.replace(/\.jsonl$/, ''), rows];
}));
const data = runs.map(load);
const models = Object.keys(data[0]).filter((m) => data.every((d) => d[m]));
// Two-sided exact binomial test on discordant pairs.
const mcnemar = (b, c) => { const n = b + c; if (!n) return 1; const k = Math.min(b, c); let p = 0, coef = 1;
  for (let i = 0; i <= k; i++) { if (i) coef = coef * (n - i + 1) / i; p += coef; } return Math.min(1, 2 * p / 2 ** n); };

const out = {};
for (const m of models) {
  const ids = Object.keys(data[0][m]).filter((id) => data.every((d) => d[m][id]));
  const right = data.map((d) => Object.fromEntries(ids.map((id) => [id, parse(d[m][id].text) === d[m][id].key])));
  const unparsed = data.map((d) => ids.filter((id) => !parse(d[m][id].text)).length);
  const saidJa = data.map((d) => ids.filter((id) => parse(d[m][id].text) === 'Ja').length);
  out[m] = { n: ids.length, runs: runs.map((r, i) => {
    const k = ids.filter((id) => right[i][id]).length;
    const b = ids.filter((id) => right[i][id] && !right[0][id]).length, c = ids.filter((id) => !right[i][id] && right[0][id]).length;
    const onKey = (v) => { const sub = ids.filter((id) => data[0][m][id].key === v); return `${sub.filter((id) => right[i][id]).length}/${sub.length}`; };
    return { run: path.basename(r), correct: k, pct: +(100 * k / ids.length).toFixed(1), unparsed: unparsed[i], saidJa: saidJa[i], rightOnJa: onKey('Ja'), rightOnNej: onKey('Nej'),
      vsFirst: i ? { gained: b, lost: c, p: +mcnemar(b, c).toFixed(4) } : null };
  }) };
}
// Holm correction across models, separately for each variant's comparison with the first run.
for (let i = 1; i < runs.length; i++) {
  const rs = Object.values(out).map((o) => o.runs[i].vsFirst).sort((a, b) => a.p - b.p);
  let run = 0; rs.forEach((v, j) => { run = Math.max(run, Math.min(1, v.p * (rs.length - j))); v.pHolm = +run.toFixed(4); });
}
for (const [m, o] of Object.entries(out)) console.log(m.padEnd(36), `n=${o.n}`, o.runs.map((r) => `${r.pct}%${r.unparsed ? ` (${r.unparsed} unp)` : ''}${r.vsFirst ? ` [+${r.vsFirst.gained}/-${r.vsFirst.lost} p=${r.vsFirst.p} holm=${r.vsFirst.pHolm}]` : ''}`).join('  |  '));
if (OUT) fs.writeFileSync(OUT, JSON.stringify({ runs: runs.map((r) => path.basename(r)), models: out }, null, 2));
