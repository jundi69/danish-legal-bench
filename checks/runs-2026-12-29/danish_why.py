"""Exploratory failure read of the Danish models (after the read rule fixed on 28 December), on the 232 shared questions."""
import glob, json, re, sys
import numpy as np
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
S = '.pod/smoke/score/'; O = sys.argv[1].rstrip('/') + '/'
it = {r['id']: r for r in L(S + 'rulings_items.jsonl')}; key = {i: r['outcome_class'] for i, r in it.items()}; four = [r['id'] for r in L(S + 'danish_4k.jsonl')]; eight = [r['id'] for r in L(S + 'danish_8k.jsonl')]
F = {'untuned 9B': 'cause-base-s%d/qwen3.5-9b', 'Munin Qwen': 'danish-s%d/munin-qwen3.5-9B', 'Munin Ministral': 'danish-s%d/munin-ministral3-8B', 'Munin Apertus': 'danish-s%d/munin-apertus-8b'}
A = {n: [{r['id']: r for r in L(O + 'results/%s.jsonl' % (f % s))} for s in (1, 2, 3)] for n, f in F.items()}
for m in ('DFM-Mimir', 'DFM-Mimir-v1.5', 'DFM-Mimir-v1.8', 'DFM-Mimir-v1.8-Mini', 'DFM-Mimir-v1.5-Micro'):
    f = O + 'results/danish-greedy/%s.jsonl' % m
    try: p = {r['id']: r for r in L(f)}
    except FileNotFoundError: continue
    if all(i in p for i in four): A[m] = [p]
a = lambda p, i: (p[i]['answer'] or '').lower()
fr = {n: np.array([np.mean([a(p, i) == key[i] for p in ps]) for i in four]) for n, ps in A.items()}; y = np.array([key[i] == 'ja' for i in four])
ik = np.array([bool(re.search(r'\bikke\b', it[i]['question'], re.I)) for i in four]); ln = np.array([len(it[i]['context']) for i in four]); lo = ln <= np.median(ln)
rep = lambda t: len(t) > 1500 and len(set(re.findall(r'[^.\n]{25,}', t[-3000:]))) < .6 * len(re.findall(r'[^.\n]{25,}', t[-3000:]))
print('%-22s right on Ja | Nej | question with "ikke" | without | shorter half | longer half | cut answers that repeat themselves | median answer chars' % 'model')
for n, ps in A.items():
    x = fr[n]; cut = [p[i] for p in ps for i in four if not p[i]['answer']]
    print('%-22s %5.1f | %5.1f | %5.1f | %5.1f | %5.1f | %5.1f | %d of %d | %d' % (n, *(100 * x[m].mean() for m in (y, ~y, ik, ~ik, lo, ~lo)), sum(rep(r['text']) for r in cut), len(cut), np.median([len(p[i]['text']) for p in ps for i in four])))
M = np.array(list(fr.values())); print('\nagreement of the per-question scores with the 9B (correlation):', {n: round(float(np.corrcoef(fr['untuned 9B'], v)[0, 1]), 2) for n, v in fr.items()})
print('questions no model gets right in most passes: %d of 232; that all do: %d' % ((M < .5).all(0).sum(), (M > .5).all(0).sum()))
R = {}
for d, tag in (('qwen3.5-9b', 'base'), ('munin-qwen3.5-9B', 'base'), ('munin-ministral3-8B', 'base'), ('munin-apertus-8b', 'base'), ('DFM-Mimir', '8k'), ('DFM-Mimir-v1.5', '8k'), ('DFM-Mimir-v1.8', '8k'), ('DFM-Mimir-v1.8-Mini', '8k'), ('DFM-Mimir-v1.5-Micro', '8k')):
    try: r = {x['id']: x['lp_ja'] - x['lp_nej'] for x in L(O + 'readout/%s/untuned.jsonl' % d) if x['set'] == tag}
    except FileNotFoundError: continue
    if all(i in r for i in eight): R[d] = np.array([r[i] for i in eight])
Y = np.array([key[i] == 'ja' for i in eight]); g = np.unique([it[i]['source_eli'] for i in eight], return_inverse=True)[1]; k = g.max() + 1
def auc(v, w=None):
    w = np.ones(len(v)) if w is None else w; c = (v[Y][:, None] > v[~Y]) + .5 * (v[Y][:, None] == v[~Y]); return w[Y] @ c @ w[~Y] / w[Y].sum() / w[~Y].sum()
rng = np.random.default_rng(0); W = [np.bincount(rng.integers(0, k, k), minlength=k)[g].astype(float) for _ in range(1000)]
z = {n: (v - v.mean()) / v.std() for n, v in R.items()}; z['mean of all of them'] = sum(z.values()) / len(z); b = [auc(z['qwen3.5-9b'], w) for w in W]
print('\nforced read-out ranking on the 346, and minus the untuned 9B (1,000 redraws of whole rulings)')
for n, v in z.items(): d = np.array([auc(v, w) for w in W]) - b; print('%-24s %.3f | %+.3f [%+.3f, %+.3f]' % (n, auc(v), auc(v) - auc(z['qwen3.5-9b']), *np.percentile(d, [2.5, 97.5])))
