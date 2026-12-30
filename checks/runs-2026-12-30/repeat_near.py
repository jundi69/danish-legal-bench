"""Exploratory: how close is each scoring question to the training files, and does the gain follow closeness?"""
import contextlib, io, sys
import numpy as np
with contextlib.redirect_stdout(io.StringIO()): exec(open('.pod/smoke/score/repeat_why.py', encoding='utf-8').read())
T = {}
for f in ('repeat_vetted', 'repeat_pool'):
    for r in L(S + f + '.jsonl'): T[r['id']] = (r['ruling'], r['messages'][1]['content'])
tr = {a for a, _ in T.values()}
print('training questions, both files:', len(T), 'rulings', len(tr))
for s, k in SET.items():
    print('%-6s rulings %d, of them also in training: %d | questions in such rulings %d | ids in training %d | no ruling known %d' % (s, len({src[i] for i in k}), len({src[i] for i in k} & tr), sum(src[i] in tr for i in k), sum(i in T for i in k), sum(src[i] is None for i in k)))
doc = [W(' '.join(split(u))) for _, u in T.values()]; voc = {}
for d in doc:
    for w in d: voc[w] = voc.get(w, 0) + 1
voc = {w: (j, np.log(len(doc) / c)) for j, (w, c) in enumerate((w, c) for w, c in voc.items() if 2 <= c)}
def vec(ds):
    M = np.zeros((len(ds), len(voc)), np.float32)
    for a, d in enumerate(ds):
        for w in d:
            if w in voc: M[a, voc[w][0]] = voc[w][1]
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-6)
best = np.zeros(len(ids)); Q = vec([W(' '.join(F[i])) for i in ids])
for a in range(0, len(doc), 500): best = np.maximum(best, (Q @ vec(doc[a:a + 500]).T).max(1))
near = dict(zip(ids, best))
for s, k in SET.items(): b = [near[i] for i in k]; print('%-6s closeness to the nearest training question: quarter points %s' % (s, np.round(np.quantile(b, [.25, .5, .75, .95]), 2)))
q = np.quantile(best, [1/3, 2/3]); print()
print('%-34s %4s %4s %4s ' % ('group', 'n', 'Ja', 'rul'), ' '.join('%-9s' % c[:9] for c in col))
for s, k in list(SET.items()) + [('all', ids)]:
    for g, a, b in (('far', -1, q[0]), ('middle', q[0], q[1]), ('near', q[1], 9)): row(s + ' ' + g, [i for i in k if a < near[i] <= b])
k = [i for i in SET['score'] if src[i] not in tr]; row('score, ruling not in training', k); row('score, ruling in training', [i for i in SET['score'] if src[i] in tr])
a = [i for i in ids if src[i] not in tr]; row('all, ruling not in training', a)
ps = lambda c, kk: sum(len(x) * auc(Z[c], x) for x in ([i for i in kk if U[i]['set'] == s] for s in SET)) / len(kk)
print('pooled, rulings not in training only: mean %.3f untuned %.3f (%d questions)' % (ps('MEAN', a), ps('untuned', a), len(a)))
# is the fresh gain smaller than on the other two sets? whole rulings redrawn
d = []
for _ in range(1000):
    o = {}
    for s, kk in SET.items():
        g = {}
        for i in kk: g.setdefault(src[i], []).append(i)
        n = list(g); pick = [i for j in rng.integers(0, len(n), len(n)) for i in g[n[j]]]; o[s] = auc(Z['MEAN'], pick) - auc(Z['untuned'], pick)
    d.append((358 * o['score'] + 220 * o['old']) / 578 - o['fresh'])
print('gain on the two older sets minus gain on fresh: %+.3f [%+.3f, %+.3f]' % (np.mean(d), *np.percentile(d, [2.5, 97.5])))
