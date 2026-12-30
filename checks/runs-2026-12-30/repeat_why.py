"""Exploratory look at the repeat's read-outs (not in the read rule, no test question): where do the trained versions gain, lose and agree?"""
import collections, json, math, re, sys
import numpy as np
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
S = '.pod/smoke/score/'; D = sys.argv[1].rstrip('/') + '/'; NEW = ['vetted-s1', 'pool-s1', 'vetted-s2', 'pool-s2']; N = ['untuned'] + NEW
R = {n: {r['id']: r for r in L(D + n + '.jsonl')} for n in N}; U = R['untuned']; key = {i: r['key'].lower() for i, r in U.items()}; ids = list(U)
it = {r['id']: r for f in ('items/auto_skat_v5_dyn_sft_train.jsonl', S + 'verdict_pool.jsonl', S + 'rulings_items.jsonl') for r in L(f)}
P = {r['id']: r for f in ('repeat_fresh_prompts', 'verdict_score_prompts', 'verdict_old_prompts') for r in L(S + f + '.jsonl')}
def split(u):
    q = u.rsplit('\n\nSpørgsmål:', 1)[-1].split('\n\nSvar med Ja')[0]; f = u.split('Sagens omstændigheder:\n', 1)[-1].split('\n\nAnvendte regler:')[0].rsplit('\n\nSpørgsmål:', 1)[0]
    return f, q
F = {i: split(P[i]['user']) for i in ids}; W = lambda t: set(re.findall(r'[a-zæøå]{3,}', t.lower()))
SET = {s: [i for i in ids if U[i]['set'] == s] for s in ('fresh', 'score', 'old')}
src = {i: (it.get(i) or {}).get('source_eli') or P[i].get('ruling') for i in ids}
V = {n: {i: round(8 * (R[n][i]['lp_ja'] - R[n][i]['lp_nej'])) / 8 for i in ids} for n in N}
def z(v):
    o = {}
    for s, k in SET.items(): a = np.array([v[i] for i in k]); o.update({i: (v[i] - a.mean()) / a.std() for i in k})
    return o
Z = {n: z(V[n]) for n in N}; Z['MEAN'] = {i: np.mean([Z[n][i] for n in NEW]) for i in ids}
def nb(f):  # word counting: naive Bayes on the words of facts and question
    c = {'ja': collections.Counter(), 'nej': collections.Counter()}; d = collections.Counter()
    for r in L(S + f + '.jsonl'):
        k = 'ja' if re.search(r'ja', r['messages'][-1]['content'].lower()) else 'nej'; d[k] += 1; c[k].update(W(' '.join(split(r['messages'][1]['content']))))
    voc = [w for w in set(c['ja']) | set(c['nej']) if c['ja'][w] + c['nej'][w] >= 5]; print('word counter fitted on', f, dict(d))
    lr = {w: (math.log((c['ja'][w] + 1) / (d['ja'] + 2)), math.log((c['nej'][w] + 1) / (d['nej'] + 2))) for w in voc}
    return z({i: sum(lr[w][0] - lr[w][1] for w in W(' '.join(F[i])) if w in lr) for i in ids})
Z['WORDS'] = nb('repeat_pool'); Z['MEAN+WORDS'] = {i: Z['MEAN'][i] + .5 * Z['WORDS'][i] for i in ids}; Z['MEAN+UNTUNED'] = {i: Z['MEAN'][i] + .5 * Z['untuned'][i] for i in ids}
def auc(v, k):
    p, n = np.array([v[i] for i in k if key[i] == 'ja']), np.array([v[i] for i in k if key[i] == 'nej']); return ((p[:, None] > n) + .5 * (p[:, None] == n)).mean() if len(p) and len(n) else float('nan')
rng = np.random.default_rng(0)
def rngd(a, b, k):  # range of the gain, whole rulings redrawn
    g = np.unique([str(src[i]) for i in k], return_inverse=True)[1]; m = g.max() + 1; y = np.array([key[i] == 'ja' for i in k]); C = []
    for v in (a, b): x = np.array([v[i] for i in k]); C.append((x[y][:, None] > x[~y]) + .5 * (x[y][:, None] == x[~y]))
    o = []
    for _ in range(1000):
        w = np.bincount(rng.integers(0, m, m), minlength=m)[g].astype(float)
        if w[y].sum() and w[~y].sum(): o.append(w[y] @ (C[0] - C[1]) @ w[~y] / w[y].sum() / w[~y].sum())
    return np.percentile(o, [2.5, 97.5])
col = N + ['MEAN', 'WORDS', 'MEAN+WORDS', 'MEAN+UNTUNED']; print('\n%-34s %4s %4s %4s ' % ('group', 'n', 'Ja', 'rul'), ' '.join('%-9s' % c[:12] for c in col), '| MEAN minus untuned')
def row(g, k):
    if sum(key[i] == 'nej' for i in k) < 10 or sum(key[i] == 'ja' for i in k) < 10: return
    print('%-34s %4d %4d %4d ' % (g, len(k), sum(key[i] == 'ja' for i in k), len({src[i] for i in k})), ' '.join('%-9.3f' % auc(Z[c], k) for c in col), '| %+.3f [%+.3f, %+.3f]' % (auc(Z['MEAN'], k) - auc(Z['untuned'], k), *rngd(Z['MEAN'], Z['untuned'], k)))
yr = lambda i: int(re.search(r'(20\d\d)', str(src[i])).group(1)); tok = {i: U[i]['prompt_tokens'] for i in ids}
for s, k in SET.items(): row('SET ' + s, k)
for s, k in SET.items():
    print(); med = np.median([tok[i] for i in k]); print('  %s: median prompt %d tokens' % (s, med))
    row(s + ' shorter half', [i for i in k if tok[i] <= med]); row(s + ' longer half', [i for i in k if tok[i] > med])
    row(s + ' question holds ikke', [i for i in k if re.search(r'\bikke\b', F[i][1], re.I)]); row(s + ' question without ikke', [i for i in k if not re.search(r'\bikke\b', F[i][1], re.I)])
    ys = sorted({yr(i) for i in k}); m = ys[len(ys) // 2]; row(s + ' before %d' % m, [i for i in k if yr(i) < m]); row(s + ' from %d' % m, [i for i in k if yr(i) >= m])
print(); a = SET['score'] + SET['old']; q = np.quantile([tok[i] for i in ids], [1/3, 2/3])
for g, k in (('all sets, up to %d tokens' % q[0], [i for i in ids if tok[i] <= q[0]]), ('all sets, up to %d tokens' % q[1], [i for i in ids if q[0] < tok[i] <= q[1]]), ('all sets, longer', [i for i in ids if tok[i] > q[1]])): row(g, k)
print('\nagreement (correlation) between read-outs, per set'); cc = N + ['WORDS']
for s, k in SET.items(): print(s, '\n', np.round(np.corrcoef(np.array([[Z[c][i] for c in cc] for i in k]).T), 2))
print('\nright answers with a cut-off taken from the OTHER two sets (best balanced accuracy there), balanced %, Ja right / Nej right')
def ba(v, k, t): j = [v[i] > t for i in k if key[i] == 'ja']; n = [v[i] <= t for i in k if key[i] == 'nej']; return 50 * (np.mean(j) + np.mean(n)), sum(j), len(j), sum(n), len(n)
for c in col[:7]:
    o = []
    for s, k in SET.items():
        oth = [i for i in ids if U[i]['set'] != s]; t = max(sorted({Z[c][i] for i in oth}), key=lambda t: ba(Z[c], oth, t)[0]); o.append('%s %.1f (%d/%d, %d/%d)' % ((s,) + ba(Z[c], k, t)))
    print('%-10s' % c, ' | '.join(o))
print('\nmissed most confidently by the mean, fresh questions'); k = SET['fresh']; bad = sorted(k, key=lambda i: -(Z['MEAN'][i] * (1 if key[i] == 'nej' else -1)))[:14]
for i in bad: r = it.get(i, {}); print('-', i, 'key', key[i], '| mean %.2f untuned %.2f |' % (Z['MEAN'][i], Z['untuned'][i]), F[i][1].strip()[:260].replace('\n', ' '), '\n     REASON:', re.sub(r'\s+', ' ', r.get('reasoning') or '')[-380:])
