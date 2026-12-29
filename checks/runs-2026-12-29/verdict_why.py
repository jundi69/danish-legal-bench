"""Exploratory look at the two-arm run's read-outs (not in the read rule): where does each trained model gain or lose against the untuned one?"""
import json, re, sys
import numpy as np
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
S = '.pod/smoke/score/'; D = sys.argv[1].rstrip('/') + '/'
it = {r['id']: r for r in L('items/auto_skat_v5_dyn_sft_train.jsonl') + L(S + 'rulings_items.jsonl')}
N = ['untuned', 'vetted-pass1', 'vetted-pass2', 'vetted-pass3', 'pool-pass1']
V = {n: {r['id']: r['lp_ja'] - r['lp_nej'] for r in L(D + n + '.jsonl')} for n in N}; st = {r['id']: r for r in L(D + 'untuned.jsonl')}
key = {i: it[i]['outcome_class'] for i in st}; score = [i for i in st if st[i]['set'] == 'score']
def auc(v, ids):
    p, n = np.array([v[i] for i in ids if key[i] == 'ja']), np.array([v[i] for i in ids if key[i] == 'nej'])
    return ((p[:, None] > n) + .5 * (p[:, None] == n)).mean() if len(p) and len(n) else float('nan')
tok = {i: st[i]['prompt_tokens'] for i in score}; q = np.quantile(list(tok.values()), [1/3, 2/3]); pool = {r['id']: r for r in L(S + 'verdict_pool.jsonl')}
nq = {}
for i in it: nq[it[i]['source_eli']] = nq.get(it[i]['source_eli'], 0) + 1
G = {'all': score, 'question holds "ikke"': [i for i in score if re.search(r'\bikke\b', it[i]['question'], re.I)], 'question without "ikke"': [i for i in score if not re.search(r'\bikke\b', it[i]['question'], re.I)],
     'short prompt': [i for i in score if tok[i] <= q[0]], 'middle': [i for i in score if q[0] < tok[i] <= q[1]], 'long prompt': [i for i in score if tok[i] > q[1]],
     '"kan ... bekræfte" question': [i for i in score if re.search(r'bekræfte', it[i]['question'], re.I)], 'other question form': [i for i in score if not re.search(r'bekræfte', it[i]['question'], re.I)]}
for y in sorted({it[i]['case_decided'][:4] for i in score}): G['decided ' + y] = [i for i in score if it[i]['case_decided'][:4] == y]
print('%-28s %4s %4s | ranking: %s' % ('group', 'n', 'Ja', '  '.join('%-12s' % n for n in N)))
for g, ids in G.items():
    if len(ids) >= 20: print('%-28s %4d %4d |          %s' % (g, len(ids), sum(key[i] == 'ja' for i in ids), '  '.join('%-12.3f' % auc(V[n], ids) for n in N)))
A = np.array([[V[n][i] for n in N] for i in score]); print('\ncorrelation between read-outs on the 358\n', np.round(np.corrcoef(A.T), 2))
print('mean score (Ja minus Nej) for Ja / for Nej questions:', {n: (round(np.mean([V[n][i] for i in score if key[i] == 'ja']), 2), round(np.mean([V[n][i] for i in score if key[i] == 'nej']), 2)) for n in N})
y = np.array([key[i] == 'ja' for i in score]); up = {n: np.array([V[n][i] for i in score]) > np.median([V[n][i] for i in score]) for n in N}
R = {n: up[n] == y for n in N}
print('upper half called Ja; right:', {n: int(R[n].sum()) for n in N}); t = N[1:]
print('questions all four trained models get wrong %d, all four right %d, of 358; untuned right on those: %d and %d' % ((~np.any([R[n] for n in t], 0)).sum(), np.all([R[n] for n in t], 0).sum(), R['untuned'][~np.any([R[n] for n in t], 0)].sum(), R['untuned'][np.all([R[n] for n in t], 0)].sum()))
z = lambda n: (A[:, N.index(n)] - A[:, N.index(n)].mean()) / A[:, N.index(n)].std()
for c in (('vetted-pass3', 'pool-pass1'), ('vetted-pass1', 'vetted-pass2', 'vetted-pass3', 'pool-pass1'), ('untuned', 'pool-pass1')): print('average of', c, 'ranking %.3f (after the fact, not a claim)' % auc(dict(zip(score, sum(z(n) for n in c))), score))
