// Model-free leak test: can the answer be predicted from words in what a model is shown, without reading the case?
// Adapted from Multi-Legal-Bench (Ovcharov 2026, arXiv 2605.29738), where a keyword scan with no model reached
// 96% on a Dutch task against a 50% baseline because the label was printed in the input.
//
// Three scans, each over three views of an item (context; context + rules; context + rules + question):
//   1. label words: "ja", "nej", "besvares med", "indstil..." (Skatterådet decisions quote the tax agency's
//      recommended answer as 'indstiller, at spørgsmålet besvares med "Nej"');
//   2. a keyword classifier: the 1, 5 or 20 words or word pairs that best separate Ja from Nej in all items but
//      one, tested on the one left out, for every item. Significance comes from re-running it with the answers shuffled
//      (permutation test), which handles the quirks of leave-one-out on small sets;
//   3. the same classifier given only the authority, to show whether answer balance per authority leaks.
// Usage: node tools/leak_scan.mjs [items.jsonl] [--perms 1000] [--out checks/leak_scan_v0.json]
import fs from 'node:fs';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const file = args.find((a) => a.endsWith('.jsonl')) || `${ROOT}items/pilot_v0.jsonl`;
const PERMS = Number(opt('--perms', 1000));
const KS = [1, 5, 20];
const OUT = opt('--out', `${ROOT}checks/leak_scan_v0.json`);
const items = fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const y = items.map((it) => (it.options[it.answer] === 'Ja' ? 1 : 0));
const group = (it) => (it.authority === 'Skatterådet' ? 'Skatterådet' : it.authority === 'Folketingets Ombudsmand' ? 'Ombudsmand' : 'Appeal boards');

const VIEWS = {
  context: (it) => it.context || '',
  'context+rules': (it) => `${it.context || ''}\n${it.rules || ''}`,
  'context+rules+question': (it) => `${it.context || ''}\n${it.rules || ''}\n${it.question || ''}`,
};

// A seeded generator, so the permutation p-values are the same on every run.
// mulberry32, in 32-bit integer arithmetic. The earlier generator multiplied past 2^53 in floating point and
// repeated after 10,466 draws, so its shuffles were not independent (found 2026-12-23).
let seed = 20261217;
const rand = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const shuffle = (a) => { const b = a.slice(); for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; };

// ---- 1. label words ---------------------------------------------------------------------------------------
const LABEL = /(?<![\p{L}])(ja|nej|besvares med|indstill\p{L}*)(?![\p{L}])/giu;
function labelScan(view) {
  const hits = [];
  items.forEach((it, i) => {
    const m = [...VIEWS[view](it).matchAll(LABEL)].map((x) => x[0].toLowerCase());
    if (m.length) hits.push({ id: it.id, answer: it.options[it.answer], words: [...new Set(m)] });
  });
  return hits;
}

// ---- 2. leave-one-out keyword classifier ---------------------------------------------------------------------
// Inside each round, with one item held out, pick the K words (or word pairs) whose presence best separates Ja
// from Nej in the other items, then predict the held-out item from those words alone (Bernoulli naive Bayes).
// K=1 is a single-keyword rule. Picking a few words per round matters: a classifier over every word drowns a
// single telling sentence (a planted "Klagen blev afvist."/"imødekommet." scored only 62% that way).
const tokens = (s) => {
  const w = s.toLowerCase().match(/\p{L}{2,}/gu) || [];
  return w.concat(w.slice(1).map((t, i) => `${w[i]} ${t}`));
};
// Present-word lists as vocabulary indices, keeping words found in at least 3 of the items being tested.
function encode(docs, idx) {
  const df = new Map();
  for (const i of idx) for (const t of new Set(docs[i])) df.set(t, (df.get(t) || 0) + 1);
  const vocab = [...df.keys()].filter((t) => df.get(t) >= 3);
  const id = new Map(vocab.map((t, j) => [t, j]));
  const X = docs.map((d) => Int32Array.from([...new Set(d)].filter((t) => id.has(t)).map((t) => id.get(t))));
  return { X, vocab };
}

// Log-probability that a word is present (or absent), seen in `count` of `n` items, smoothed.
const lnP = (count, n, present) => { const q = (count + 1) / (n + 2); return Math.log(present ? q : 1 - q); };
// How far a word's presence moves the odds depends only on its count in each class, so it is computed once per pair of
// counts: entry [a * (n1 + 1) + b] is for a word in a of n0 Nej items and b of n1 Ja items.
const scoreTables = new Map();
function scoreTable(n0, n1) {
  const key = `${n0},${n1}`;
  if (!scoreTables.has(key)) {
    const t = new Float64Array((n0 + 1) * (n1 + 1));
    for (let a = 0; a <= n0; a++) for (let b = 0; b <= n1; b++) t[a * (n1 + 1) + b] = Math.abs(lnP(b, n1, true) - lnP(a, n0, true)) + Math.abs(lnP(b, n1, false) - lnP(a, n0, false));
    scoreTables.set(key, t);
  }
  return scoreTables.get(key);
}

function looAcc({ X, vocab }, lab, idx, K, picks = null) {
  const V = vocab.length, df = [new Int32Array(V), new Int32Array(V)], n = [0, 0];
  for (const i of idx) { n[lab[i]]++; for (const j of X[i]) df[lab[i]][j]++; }
  const has = new Uint8Array(V);
  let right = 0;
  for (const i of idx) {
    const own = lab[i];
    for (const j of X[i]) df[own][j]--;
    n[own]--;
    const table = scoreTable(n[0], n[1]), width = n[1] + 1;
    const top = []; // [score, j], best K by how far presence moves the odds
    for (let j = 0; j < V; j++) {
      const sc = table[df[0][j] * width + df[1][j]];
      if (top.length < K || sc > top[top.length - 1][0]) {
        top.push([sc, j]); top.sort((a, b) => b[0] - a[0]); if (top.length > K) top.pop();
      }
    }
    if (picks) for (const [, j] of top) picks.set(vocab[j], (picks.get(vocab[j]) || 0) + 1);
    for (const j of X[i]) has[j] = 1;
    const s = [0, 1].map((k) => Math.log((n[k] + 1) / (n[0] + n[1] + 2)) + top.reduce((acc, [, j]) => acc + lnP(df[k][j], n[k], has[j] === 1), 0));
    for (const j of X[i]) has[j] = 0;
    for (const j of X[i]) df[own][j]++;
    n[own]++;
    const p = s[1] > s[0] ? 1 : s[1] < s[0] ? 0 : 0.5;
    right += p === 0.5 ? 0.5 : p === lab[i] ? 1 : 0;
  }
  return right / idx.length;
}

function permTest(docs, idx, K) {
  const enc = encode(docs, idx);
  const picks = new Map();
  const acc = looAcc(enc, y, idx, K, picks);
  let ge = 0;
  for (let p = 0; p < PERMS; p++) {
    const sh = shuffle(idx.map((i) => y[i]));
    const lab = y.slice(); idx.forEach((i, j) => { lab[i] = sh[j]; });
    if (looAcc(enc, lab, idx, K) >= acc - 1e-12) ge++;
  }
  const words = [...picks].sort((a, b) => b[1] - a[1]).slice(0, Math.min(K, 5)).map(([t, c]) => `${t} ${c}/${idx.length}`);
  return { right: Math.round(acc * idx.length * 2) / 2, n: idx.length, acc, p: (ge + 1) / (PERMS + 1), words };
}

// Words that most separate Ja from Nej over all items: smoothed log-odds, shown so a leak can be traced to its words.
function topCues(docs, k = 8) {
  const tot = [new Map(), new Map()], N = [0, 0], df = new Map();
  docs.forEach((d, i) => { for (const t of new Set(d)) { tot[y[i]].set(t, (tot[y[i]].get(t) || 0) + 1); N[y[i]]++; df.set(t, (df.get(t) || 0) + 1); } });
  const lo = [...df.keys()].filter((t) => df.get(t) >= 4).map((t) => [t, Math.log(((tot[1].get(t) || 0) + 1) / (N[1] + 1)) - Math.log(((tot[0].get(t) || 0) + 1) / (N[0] + 1))]);
  lo.sort((a, b) => b[1] - a[1]);
  const fmt = ([t, v]) => `${t} (${v > 0 ? '+' : ''}${v.toFixed(2)})`;
  return { ja: lo.slice(0, k).map(fmt), nej: lo.slice(-k).reverse().map(fmt) };
}

// ---- run ----------------------------------------------------------------------------------------------------
const groups = ['Skatterådet', 'Appeal boards', 'Ombudsmand'];
const all = items.map((_, i) => i);
const byGroup = Object.fromEntries(groups.map((g) => [g, all.filter((i) => group(items[i]) === g)]));
const out = { file: file.replace(ROOT, ''), items: items.length, ja: y.filter(Boolean).length, perms: PERMS, views: {} };

console.log(`${items.length} items (${out.ja} Ja / ${items.length - out.ja} Nej), ${PERMS} permutations per test\n`);
for (const view of Object.keys(VIEWS)) {
  const docs = items.map((it) => tokens(VIEWS[view](it)));
  const res = { labelWords: labelScan(view), keywords: {}, topCues: topCues(docs) };
  for (const K of KS) {
    res.keywords[`top${K}`] = { all: permTest(docs, all, K) };
    for (const g of groups) res.keywords[`top${K}`][g] = permTest(docs, byGroup[g], K);
  }
  console.log(`== view: ${view}`);
  console.log(`  label words in ${res.labelWords.length} items${res.labelWords.length ? ':' : ''}`);
  for (const h of res.labelWords) console.log(`    ${h.id} (answer ${h.answer}): ${h.words.join(', ')}`);
  for (const [kk, rs] of Object.entries(res.keywords)) for (const [g, r] of Object.entries(rs))
    console.log(`  ${kk.padEnd(5)} ${g.padEnd(13)} ${String(r.right).padStart(4)}/${r.n}  (${(100 * r.acc).toFixed(0)}%, permutation p=${r.p.toFixed(3)})  picked: ${r.words.join(', ')}`);
  console.log(`  words leaning Ja:  ${res.topCues.ja.join(', ')}`);
  console.log(`  words leaning Nej: ${res.topCues.nej.join(', ')}\n`);
  out.views[view] = res;
}

// ---- 3. authority alone --------------------------------------------------------------------------------------
const auth = permTest(items.map((it) => [`authority:${it.authority}`]), all, 1);
out.authorityOnly = auth;
console.log(`== authority alone: ${auth.right}/${auth.n} (${(100 * auth.acc).toFixed(0)}%, permutation p=${auth.p.toFixed(3)})`);

fs.writeFileSync(OUT, JSON.stringify(out, null, 1) + '\n');
console.log(`\nwrote ${OUT.replace(ROOT, '')}`);
