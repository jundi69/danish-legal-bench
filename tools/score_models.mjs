// Score saved model answers: accuracy and balanced accuracy per model with 95% intervals, and paired comparisons.
//
//   node tools/score_models.mjs results/<run> [--items items/pilot_v0.jsonl] [--after 2026-01-01] [--out <file>.json]
//
// Balanced accuracy is the mean of the share right on Ja items and on Nej items, so always answering one way scores
// 50% whatever the mix of keys. Its interval, and the interval of the difference between two models, come from
// resampling whole decisions, or whole series of decisions on the same matter where the items carry a `series`
// (2,000 draws, seeded), because such questions share their facts.
//
// An unparsed answer or an API error counts as wrong, and is reported, so a model cannot gain by failing to answer.
// --after keeps only items published after a date, for models whose training cutoff falls inside the item range.
// Paired comparisons use McNemar's exact test on the items where two models disagree, Holm-corrected across all
// pairs (as in Multi-Legal-Bench, Ovcharov 2026). With 50 items only large gaps can be told apart from noise.
import fs from 'node:fs';
import path from 'node:path';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const VALUED = new Set(['--items', '--after', '--out', '--seed']);
const dir = args.find((a, i) => !a.startsWith('--') && !VALUED.has(args[i - 1])) || '';
if (!dir || !fs.existsSync(dir)) { console.error('give a results/<run> folder'); process.exit(2); }
const ITEMS = opt('--items', `${ROOT}items/pilot_v0.jsonl`);
const AFTER = opt('--after', '');
const OUT = opt('--out', path.join(dir, `scores${AFTER ? '_after_' + AFTER : ''}.json`));

const items = fs.readFileSync(ITEMS, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l))
  .filter((it) => !AFTER || it.published > AFTER);
const group = (it) => (it.authority === 'Skatterådet' ? 'Skatterådet' : it.authority === 'Folketingets Ombudsmand' ? 'Ombudsmand' : 'Appeal boards');
const GROUPS = ['Skatterådet', 'Appeal boards', 'Ombudsmand'];

// Wilson score interval for k of n.
function wilson(k, n, z = 1.96) {
  if (!n) return [0, 0];
  const p = k / n, d = 1 + z * z / n, c = p + z * z / (2 * n), h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n));
  return [(c - h) / d, (c + h) / d];
}
// Balanced accuracy of a true/false "correct" list over item indexes idx (repeats allowed); a class with no item is skipped.
const isJa = items.map((it) => it.options[it.answer] === 'Ja');
function balanced(correct, idx) {
  let rj = 0, nj = 0, rn = 0, nn = 0;
  for (const i of idx) { if (isJa[i]) { nj++; if (correct[i]) rj++; } else { nn++; if (correct[i]) rn++; } }
  if (!nj || !nn) return nj ? rj / nj : nn ? rn / nn : 0;
  return (rj / nj + rn / nn) / 2;
}
// Resamples of the item indexes, drawn decision by decision.
let seed = Number(opt('--seed', 20261221));
const rnd = () => {
  seed = (seed + 0x6D2B79F5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
// A unit is a series of decisions on the same matter when the items carry one (tools/merge_test_sets.mjs), else a decision.
const byDecision = Object.values(items.reduce((m, it, i) => { (m[it.series || it.source_eli] ||= []).push(i); return m; }, {}));
const ALL = items.map((_, i) => i);
const DRAWS = Array.from({ length: 2000 }, () => byDecision.flatMap(() => byDecision[Math.floor(rnd() * byDecision.length)]));
const interval = (xs) => { const v = [...xs].sort((a, b) => a - b); return [v[Math.floor(0.025 * v.length)], v[Math.ceil(0.975 * v.length) - 1]]; };
// Two-sided exact binomial (McNemar) p-value for b against c discordant pairs.
function mcnemar(b, c) {
  const n = b + c; if (!n) return 1;
  const k = Math.min(b, c);
  let lnC = 0, tail = 0;
  for (let i = 0; i <= k; i++) { if (i > 0) lnC += Math.log(n - i + 1) - Math.log(i); tail += Math.exp(lnC - n * Math.LN2); }
  return Math.min(1, 2 * tail);
}

const models = {};
for (const f of fs.readdirSync(dir).filter((f) => f.endsWith('.jsonl'))) {
  const rows = fs.readFileSync(path.join(dir, f), 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
  const last = new Map(); for (const r of rows) if (!last.has(r.id) || last.get(r.id).error) last.set(r.id, r);
  models[rows[0].model] = last;
}

const table = [];
for (const [model, ans] of Object.entries(models)) {
  const correct = items.map((it) => ans.get(it.id)?.correct === true);
  const k = correct.filter(Boolean).length;
  const missing = items.filter((it) => !ans.has(it.id)).length;
  const errors = items.filter((it) => ans.get(it.id)?.error).length;
  const unparsed = items.filter((it) => ans.has(it.id) && !ans.get(it.id).error && !ans.get(it.id).answer).length;
  const saidJa = items.filter((it) => ans.get(it.id)?.answer === 'Ja').length;
  const cost = items.reduce((s, it) => s + (ans.get(it.id)?.cost || 0), 0);
  const byGroup = Object.fromEntries(GROUPS.map((g) => {
    const idx = items.map((it, i) => [it, i]).filter(([it]) => group(it) === g);
    return [g, { right: idx.filter(([, i]) => correct[i]).length, n: idx.length }];
  }));
  const rightOnJa = correct.filter((c, i) => c && isJa[i]).length;
  table.push({ model, right: k, n: items.length, acc: k / items.length, ci95: wilson(k, items.length),
    balanced: balanced(correct, ALL), balancedCi95: interval(DRAWS.map((d) => balanced(correct, d))),
    rightOnJa, rightOnNej: k - rightOnJa, byGroup, saidJa, missing, errors, unparsed, cost, correct });
}
table.sort((a, b) => b.acc - a.acc);

const pairs = [];
for (let a = 0; a < table.length; a++) for (let b = a + 1; b < table.length; b++) {
  let onlyA = 0, onlyB = 0;
  table[a].correct.forEach((x, i) => { const yv = table[b].correct[i]; if (x && !yv) onlyA++; if (!x && yv) onlyB++; });
  const diffs = DRAWS.map((d) => balanced(table[a].correct, d) - balanced(table[b].correct, d));
  pairs.push({ a: table[a].model, b: table[b].model, onlyA, onlyB, p: mcnemar(onlyA, onlyB),
    balancedDiff: table[a].balanced - table[b].balanced, balancedDiffCi95: interval(diffs) });
}
// Holm step-down correction.
const order = pairs.map((p, i) => [p.p, i]).sort((x, y) => x[0] - y[0]);
let running = 0;
order.forEach(([p, i], r) => { running = Math.max(running, Math.min(1, (pairs.length - r) * p)); pairs[i].pHolm = running; });

const pct = (x) => `${(100 * x).toFixed(0)}%`;
const ja = items.filter((it) => it.options[it.answer] === 'Ja').length;
console.log(`${items.length} items in ${byDecision.length} resampling units${AFTER ? ` published after ${AFTER}` : ''}; always answering Ja scores ${ja}/${items.length}, always Nej ${items.length - ja}/${items.length}, and either scores 50% balanced\n`);
for (const t of table) {
  const g = GROUPS.map((x) => `${x} ${t.byGroup[x].right}/${t.byGroup[x].n}`).join(', ');
  const flags = [t.missing && `${t.missing} not asked`, t.errors && `${t.errors} errors`, t.unparsed && `${t.unparsed} unparsed`].filter(Boolean).join(', ');
  console.log(`${t.model.padEnd(40)} ${String(t.right).padStart(2)}/${t.n} ${pct(t.acc).padStart(4)} [${pct(t.ci95[0])}-${pct(t.ci95[1])}]  balanced ${pct(t.balanced)} [${pct(t.balancedCi95[0])}-${pct(t.balancedCi95[1])}]  Ja ${t.rightOnJa}/${ja} Nej ${t.rightOnNej}/${items.length - ja}  said Ja ${t.saidJa}  $${t.cost.toFixed(2)}  ${g}${flags ? '  (' + flags + ')' : ''}`);
}
const sig = pairs.filter((p) => p.pHolm < 0.05);
console.log(`\npaired differences significant after Holm correction (p<0.05): ${sig.length ? '' : 'none'}`);
for (const p of sig) console.log(`  ${p.a} vs ${p.b}: ${p.onlyA} items only the first got right, ${p.onlyB} only the second; p=${p.pHolm.toFixed(3)}`);
const apart = pairs.filter((p) => p.balancedDiffCi95[0] > 0 || p.balancedDiffCi95[1] < 0);
console.log(`\nbalanced-accuracy differences whose 95% interval excludes zero (resampled by decision, not corrected for the number of pairs): ${apart.length ? '' : 'none'}`);
for (const p of apart) console.log(`  ${p.a} vs ${p.b}: ${(100 * p.balancedDiff).toFixed(1)} points [${(100 * p.balancedDiffCi95[0]).toFixed(1)} to ${(100 * p.balancedDiffCi95[1]).toFixed(1)}]`);

for (const t of table) delete t.correct;
fs.writeFileSync(OUT, JSON.stringify({ run: path.basename(dir), items: items.length, after: AFTER || null, models: table, pairs }, null, 1) + '\n');
console.log(`\nwrote ${OUT}`);
