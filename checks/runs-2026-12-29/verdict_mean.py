"""Exploratory, after the read rule: the plain mean of all four trained read-outs (each scaled to mean 0, spread 1) against the untuned one. Whole rulings redrawn."""
import json, sys
import numpy as np
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
S = '.pod/smoke/score/'; D = sys.argv[1].rstrip('/') + '/'
it = {r['id']: r for r in L('items/auto_skat_v5_dyn_sft_train.jsonl') + L(S + 'rulings_items.jsonl')}; clean = set(json.load(open('.pod/clean_ids_249.json')))
N = ['untuned', 'vetted-pass1', 'vetted-pass2', 'vetted-pass3', 'pool-pass1']; R = {n: {r['id']: r for r in L(D + n + '.jsonl')} for n in N}
sets = {'358': [i for i, r in R['untuned'].items() if r['set'] == 'score'], '220': [i for i, r in R['untuned'].items() if r['set'] == 'old']}; sets['the 249'] = [i for i in sets['358'] if i in clean]
for name, ids in sets.items():
    y = np.array([it[i]['outcome_class'] == 'ja' for i in ids]); g = np.unique([it[i]['source_eli'] for i in ids], return_inverse=True)[1]; k = g.max() + 1
    v = {n: np.array([R[n][i]['lp_ja'] - R[n][i]['lp_nej'] for i in ids]) for n in N}; z = {n: (x - x.mean()) / x.std() for n, x in v.items()}
    z['mean of four'] = sum(z[n] for n in N[1:]) / 4; z['mean of two headlines'] = (z['vetted-pass3'] + z['pool-pass1']) / 2; z['mean of pass 2 and pool'] = (z['vetted-pass2'] + z['pool-pass1']) / 2
    C = {n: (x[y][:, None] > x[~y]) + .5 * (x[y][:, None] == x[~y]) for n, x in z.items()}; rng = np.random.default_rng(0); d = {n: [] for n in C}
    for _ in range(2000):
        w = np.bincount(rng.integers(0, k, k), minlength=k)[g].astype(float); a, b = w[y], w[~y]; q = {n: a @ c @ b / a.sum() / b.sum() for n, c in C.items()}
        for n in C: d[n].append(q[n] - q['untuned'])
    for n in list(C)[5:]: print('%-10s %-24s ranking %.3f | minus untuned %+.3f [%+.3f, %+.3f] | right when the upper half is called Ja %.1f%%' % (name, n, C[n].mean(), C[n].mean() - C['untuned'].mean(), *np.percentile(d[n], [2.5, 97.5]), 100 * np.mean((z[n] > np.median(z[n])) == y)))
