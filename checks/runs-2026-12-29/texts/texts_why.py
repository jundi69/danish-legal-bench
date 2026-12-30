"""Exploratory, after the read rule: why did the texts not help, and why did the cited rulings do better this afternoon under another heading?"""
import json, re, sys, collections
import numpy as np
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
S = '.pod/smoke/score/'; N = S + 'result_texts/unpack/out/'; O = S + 'result_danish/unpack/out/'; it = {r['id']: r for r in L(S + 'rulings_items.jsonl')}; key = {i: r['outcome_class'] for i, r in it.items()}
def ps(d, run): return [{x['id']: (x['answer'] or '').lower() for x in L(d + 'results/%s-s%d/qwen3.5-9b.jsonl' % (run, s))} for s in (1, 2, 3)]
A = {'base now': ps(N, 'cause_base'), 'base before': ps(O, 'cause-base'), 'rulings now': ps(N, 'texts_cited_rulings'), 'rulings before': ps(O, 'cause-rulings'), 'all cited': ps(N, 'texts_cited'), 'found': ps(N, 'texts_found'), 'unrelated': ps(N, 'texts_unrelated')}
def ro(d): q = collections.defaultdict(dict); [q[r['set']].__setitem__(r['id'], r['lp_ja'] - r['lp_nej']) for r in L(d + 'readout/qwen3.5-9b/untuned.jsonl')]; return q
n, o = ro(N), ro(O); V = {'base now': n['base'], 'base before': o['base'], 'rulings now': n['cited_rulings'], 'rulings before': o['rulings'], 'all cited': n['cited'], 'found': n['found'], 'unrelated': n['unrelated']}
def test(ids, a, b):
    G = np.unique([it[i]['source_eli'] for i in ids], return_inverse=True)[1]; k = G.max() + 1; g = np.random.default_rng(0); W = np.array([np.bincount(g.integers(0, k, k), minlength=k)[G] for _ in range(2000)], float); y = np.array([key[i] == 'ja' for i in ids])
    d = np.array([np.mean([p[i] == key[i] for p in A[a]]) - np.mean([p[i] == key[i] for p in A[b]]) for i in ids]); C = lambda v: (lambda x: (x[y][:, None] > x[~y]) + .5 * (x[y][:, None] == x[~y]))(np.array([v[i] for i in ids])); D = C(V[a]) - C(V[b]); r = [w[y] @ D @ w[~y] / w[y].sum() / w[~y].sum() for w in W]
    print('   %-15s minus %-12s right %+.1f [%+.1f, %+.1f] | ranking %.3f against %.3f, %+.3f [%+.3f, %+.3f]' % (a, b, 100 * d.mean(), *np.percentile(100 * (W @ d) / W.sum(1), [2.5, 97.5]), C(V[a]).mean(), C(V[b]).mean(), D.mean(), *np.percentile(r, [2.5, 97.5])))
R = list(o['rulings']); print('the 203 questions with a cited ruling')
for a, b in (('rulings now', 'base now'), ('rulings before', 'base before'), ('rulings now', 'rulings before'), ('base now', 'base before')): test(R, a, b)
ja = lambda k, ids: 100 * np.mean([p[i] == 'ja' for p in A[k] for i in ids]); print('   says Ja:', {k: round(ja(k, R), 1) for k in ('base now', 'base before', 'rulings now', 'rulings before')})
print('all 358'); [test(list(it), a, 'base now') for a in ('rulings now', 'all cited', 'found', 'unrelated')]
print('\nif the upper half of the forced read-out is called Ja, right on all 358:', {k: round(100 * np.mean([(v[i] > np.median(list(v.values()))) == (key[i] == 'ja') for i in it]), 1) for k, v in V.items() if len(v) == 358})
used = json.load(open(S + 'texts_used.json')); sys.path.insert(0, '.')
from danish_tax_rulings.rulings import Rulings
by = {r['skm']: r for r in Rulings().rows}
def out(s):
    t = re.sub(r'\s+', ' ', (by[s]['summary'] or ''))[:700]; neg = len(re.findall(r'\bikke\s+(?:be- ?)?bekræfte|afviste|kunne ikke|Svar\W*(?:\d\W*)?Nej', t, re.I)); pos = len(re.findall(r'bekræftede|kunne bekræfte|kan bekræfte|Svar\W*(?:\d\W*)?Ja\b', t, re.I)); return 1 if pos > neg else -1 if neg > pos else 0
for arm, runs in (('cited_rulings', 'rulings now'), ('found', 'found'), ('unrelated', 'unrelated')):
    s = {i: sum(out(x) for k, x in used[arm].get(i, []) if k == 'ruling') for i in it}; g = {'mostly Ja rulings': [i for i in s if s[i] > 0], 'mostly Nej rulings': [i for i in s if s[i] < 0]}; print('\n' + arm)
    for nm, ids in g.items(): print('   %-19s %3d questions | key is Ja in %.0f%% | model says Ja: base %.0f%%, with the texts %.0f%% | right: base %.1f%%, with %.1f%%' % (nm, len(ids), 100 * np.mean([key[i] == 'ja' for i in ids]), ja('base now', ids), ja(runs, ids), 100 * np.mean([p[i] == key[i] for p in A['base now'] for i in ids]), 100 * np.mean([p[i] == key[i] for p in A[runs] for i in ids])))
T = {x['id']: x for x in L(N + 'results/texts_found-s1/qwen3.5-9b.jsonl')}; men = lambda f, pat: 100 * np.mean([bool(re.search(pat, x['text'], re.I)) for x in L(N + 'results/%s-s1/qwen3.5-9b.jsonl' % f)])
print('\nanswers that mention an added text (SKM number, vejledning, lovforslag/bemærkninger):', {f: [round(men(f, p)) for p in (r'SKM\s?\d{4}', r'vejledning', r'lovforslag|bemærkninger|forarbejder')] for f in ('cause_base', 'texts_cited', 'texts_found', 'texts_unrelated')})
