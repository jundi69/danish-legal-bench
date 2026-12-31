// Shortcut baseline: how well can Ja/Nej be guessed from surface features, with no legal reasoning?
//
// A logistic regression on word presence and text lengths, trained on the supervised training items and scored on
// the test items. A fine-tuned model must beat this, or its gain may be the same surface patterns.
// Feature sets: "question" (words of the question), "all" (words of question, facts and law), each with log lengths.
// The L2 penalty is chosen by 5-fold cross-validation over the training and validation items together, with whole
// decisions kept in one fold; the model is then fitted on all of them and the test items are scored once per feature
// set. (Until 2026-12-21 the penalty was chosen on the validation items alone. With about 60 of them the choice, and
// with it the test score, moved by several points whenever a few training rows changed.)
// The bar for a trained model is the "all" set, which sees what the model sees.
//
//   node tools/shortcut_baseline.mjs [--train items/auto_skat_v4_sft_train.jsonl] [--val items/auto_skat_v4_sft_val.jsonl] \
//        --test items/auto_skat_v4_test_law.jsonl [--out checks/shortcut_baseline_auto_skat_v4.json]
import fs from 'node:fs';

const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const read = (f) => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
const val = read(opt('--val', 'items/auto_skat_v4_sft_val.jsonl'));
const train = [...read(opt('--train', 'items/auto_skat_v4_sft_train.jsonl')), ...val];
const FOLDS = 5;
const decisions = [...new Set(train.map((it) => it.source_eli))].sort();
const fold = train.map((it) => decisions.indexOf(it.source_eli) % FOLDS);
const test = read(opt('--test', 'items/auto_skat_v4_test_law.jsonl'));
const OUT = opt('--out', '');
const y = (it) => (it.options[it.answer] === 'Ja' ? 1 : 0);
const words = (s) => new Set((s || '').toLowerCase().match(/\p{L}{3,}/gu) || []);

function featurizer(set) {
  const text = (it) => (set === 'question' ? it.question : `${it.question}\n${it.context}\n${it.rules || ''}`);
  const df = new Map();
  for (const it of train) for (const w of words(text(it))) df.set(w, (df.get(w) || 0) + 1);
  const vocab = [...df].filter(([, n]) => n >= 5 && n <= train.length * 0.9).map(([w]) => w);
  const index = new Map(vocab.map((w, i) => [w, i]));
  const nLen = 3;
  return { dim: vocab.length + nLen, vocab, f(it) {
    const idx = []; for (const w of words(text(it))) if (index.has(w)) idx.push(index.get(w));
    const lens = [it.question.length, it.context.length, (it.rules || '').length].map((n) => Math.log(1 + n) / 10);
    return { idx: Int32Array.from(idx), lens };
  } };
}

function fit(X, Y, dim, nWords, l2, epochs = 300, lr = 0.5) {
  const w = new Float64Array(dim); let b = 0;
  for (let e = 0; e < epochs; e++) {
    const g = new Float64Array(dim); let gb = 0;
    for (let i = 0; i < X.length; i++) {
      const p = predict(X[i], w, b, nWords), d = p - Y[i];
      const { idx } = X[i]; for (let k = 0; k < idx.length; k++) g[idx[k]] += d;
      X[i].lens.forEach((v, k) => { g[nWords + k] += d * v; });
      gb += d;
    }
    for (let j = 0; j < dim; j++) w[j] -= lr * (g[j] / X.length + l2 * w[j]);
    b -= lr * gb / X.length;
  }
  return { w, b };
}
function predict(x, w, b, nWords) {
  let z = b; for (let k = 0; k < x.idx.length; k++) z += w[x.idx[k]]; x.lens.forEach((v, k) => { z += w[nWords + k] * v; });
  return 1 / (1 + Math.exp(-z));
}
const acc = (X, Y, m, nWords) => X.filter((x, i) => (predict(x, m.w, m.b, nWords) >= 0.5 ? 1 : 0) === Y[i]).length;
function wilson(k, n, z = 1.96) { const p = k / n, d = 1 + z * z / n, c = p + z * z / (2 * n), h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return [(c - h) / d, (c + h) / d].map((v) => +(100 * v).toFixed(1)); }

const result = { trainAndVal: train.length, folds: FOLDS, test: test.length, sets: {} };
for (const set of ['question', 'all']) {
  const F = featurizer(set), nWords = F.vocab.length;
  const [Xtr, Xte] = [train, test].map((l) => l.map((it) => F.f(it)));
  const [Ytr, Yte] = [train, test].map((l) => l.map(y));
  let best = null;
  for (const l2 of [0.3, 0.1, 0.03, 0.01, 0.003, 0.001]) {
    let v = 0;
    for (let k = 0; k < FOLDS; k++) {
      const inF = (i) => fold[i] === k;
      const m = fit(Xtr.filter((_, i) => !inF(i)), Ytr.filter((_, i) => !inF(i)), F.dim, nWords, l2);
      v += acc(Xtr.filter((_, i) => inF(i)), Ytr.filter((_, i) => inF(i)), m, nWords);
    }
    if (!best || v > best.v) best = { l2, v };
  }
  best.m = fit(Xtr, Ytr, F.dim, nWords, best.l2);
  const said = Xte.map((x) => (predict(x, best.m.w, best.m.b, nWords) >= 0.5 ? 1 : 0));
  // Per class, and their mean (balanced accuracy): on a test set that is not half Ja, plain accuracy rewards saying Ja.
  const cls = (v) => [Yte.filter((t, j) => t === v && said[j] === v).length, Yte.filter((t) => t === v).length];
  const [jaR, jaN] = cls(1), [nejR, nejN] = cls(0), balanced = +(50 * (jaR / jaN + nejR / nejN)).toFixed(1);
  const k = jaR + nejR, saidJa = said.filter(Boolean).length;
  const top = [...best.m.w.slice(0, nWords)].map((v, i) => [F.vocab[i], +v.toFixed(2)]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 12);
  result.sets[set] = { features: F.dim, l2: best.l2, trainAcc: +(100 * acc(Xtr, Ytr, best.m, nWords) / train.length).toFixed(1),
    cvRight: best.v, cvN: train.length, testRight: k, testN: test.length, testPct: +(100 * k / test.length).toFixed(1), testCi95: wilson(k, test.length), rightOnJa: `${jaR}/${jaN}`, rightOnNej: `${nejR}/${nejN}`, balancedPct: balanced, saidJa, topWords: top };
  console.log(`${set.padEnd(9)} features ${F.dim}  l2 ${best.l2}  train ${result.sets[set].trainAcc}%  cross-validation ${best.v}/${train.length}  test ${k}/${test.length} = ${result.sets[set].testPct}% (95% ${result.sets[set].testCi95.join('-')})  Ja ${jaR}/${jaN}  Nej ${nejR}/${nejN}  balanced ${balanced}%`);
  console.log('  strongest words:', top.map(([w, v]) => `${w} ${v > 0 ? '+' : ''}${v}`).join(', '));
}
if (OUT) fs.writeFileSync(OUT, JSON.stringify(result, null, 2));
