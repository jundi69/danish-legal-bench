"""Cause tests: paired change in ranking with the added text (forced read-out, and Ja votes of three passes). 2,000 redraws of whole rulings."""
import json, sys
import numpy as np
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
S = '.pod/smoke/score/'; O = sys.argv[1].rstrip('/') + '/'
it = {r['id']: r for r in L(S + 'rulings_items.jsonl')}; clean = set(json.load(open('.pod/clean_ids_249.json')))
q = {}; [q.setdefault(r['set'], {}).__setitem__(r['id'], r['lp_ja'] - r['lp_nej']) for r in L(O + 'readout/qwen3.5-9b/untuned.jsonl')]
def votes(k):
    P = [{r['id']: (r['answer'] or '').lower() for r in L(O + 'results/cause-%s-s%d/qwen3.5-9b.jsonl' % (k, s))} for s in (1, 2, 3)]
    return {i: (lambda a: np.mean([x == 'ja' for x in a]) if a else .5)([p[i] for p in P if p[i]]) for i in P[0]}
v = {k: votes(k) for k in ('base', 'practice', 'rulings')}; base = {r['id']: r['user'] for r in L(S + 'cause_base.jsonl')}
withp = [r['id'] for r in L(S + 'cause_practice.jsonl') if r['user'] != base[r['id']]]; rul = list(v['rulings'])
for k, ids, t in (('practice', withp, '312'), ('practice', [i for i in withp if i in clean], '225 of the 249'), ('rulings', rul, '203'), ('rulings', [i for i in rul if i in clean], '%d of the 249' % sum(i in clean for i in rul))):
    y = np.array([it[i]['outcome_class'] == 'ja' for i in ids]); g = np.unique([it[i]['source_eli'] for i in ids], return_inverse=True)[1]; n = g.max() + 1
    for nm, d in (('forced read-out', q), ('votes', v)):
        C = []
        for s in ('base', k):
            x = np.array([d[s][i] for i in ids]); C.append((x[y][:, None] > x[~y]) + .5 * (x[y][:, None] == x[~y]))
        rng = np.random.default_rng(0); z = []
        for _ in range(2000):
            w = np.bincount(rng.integers(0, n, n), minlength=n)[g].astype(float); a, b = w[y], w[~y]; z.append(a @ (C[1] - C[0]) @ b / a.sum() / b.sum())
        print('%-9s %-10s %-16s ranking %.3f to %.3f, change %+.3f [%+.3f, %+.3f]' % (k, t, nm, C[0].mean(), C[1].mean(), C[1].mean() - C[0].mean(), *np.percentile(z, [2.5, 97.5])))
