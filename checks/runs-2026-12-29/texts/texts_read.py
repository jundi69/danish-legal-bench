"""Read the missing-texts test by the rule fixed before the run (2026-12-29).   python .pod/smoke/score/texts_read.py <unpacked out folder>
Ranges: 2,000 redraws of whole rulings, seed 0. As scored a missing answer is wrong; beside it, counted as half right."""
import json, os, sys, collections
import numpy as np
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
S = '.pod/smoke/score/'; O = sys.argv[1].rstrip('/') + '/'; it = {r['id']: r for r in L(S + 'rulings_items.jsonl')}; key = {i: r['outcome_class'] for i, r in it.items()}; ALL = list(it)
used = json.load(open(S + 'texts_used.json')); ARM = {'base': 'cause_base', 'cited': 'texts_cited', 'cited_rulings': 'texts_cited_rulings', 'found': 'texts_found', 'unrelated': 'texts_unrelated'}
A = {}
for k, f in ARM.items():
    A[k] = []
    for s in (1, 2, 3):
        p = O + 'results/%s-s%d/qwen3.5-9b.jsonl' % (f, s); r = {x['id']: x for x in L(p)} if os.path.exists(p) else {}
        if len(r) != 358 or any('error' in x for x in r.values()): print('NOT SCORED', k, s, len(r), 'rows'); continue
        assert all(key[i] == x['key'].lower() for i, x in r.items()); A[k].append({i: (x['answer'] or '').lower() or None for i, x in r.items()})
q = collections.defaultdict(dict); [q[r['set']].__setitem__(r['id'], r['lp_ja'] - r['lp_nej']) for r in L(O + 'readout/qwen3.5-9b/untuned.jsonl')]
fr = lambda k, ids, m=0.: np.array([np.mean([m if p[i] is None else p[i] == key[i] for p in A[k]]) for i in ids], float)
def C(v, ids): y = np.array([key[i] == 'ja' for i in ids]); x = np.array([v[i] for i in ids]); return (x[y][:, None] > x[~y]) + .5 * (x[y][:, None] == x[~y])
g = C(q['base'], ALL).mean(); print('GATE untuned read-out ranking on the base prompts: %.3f (0.627 on two machines today)  %s' % (g, 'PASS' if abs(g - .627) < .004 else 'FAIL'))
n = min(len(v) for v in A.values()); print('passes used per set:', n); A = {k: v[:n] for k, v in A.items()}
has = [i for i in ALL if used['cited'].get(i)]; kinds = lambda k: [i for i in ALL if any(a == k for a, _ in used['cited'].get(i, []))]
def show(ids, name, pairs):
    G = np.unique([it[i]['source_eli'] for i in ids], return_inverse=True)[1]; k = G.max() + 1; rng = np.random.default_rng(0); W = np.array([np.bincount(rng.integers(0, k, k), minlength=k)[G] for _ in range(2000)], float); y = np.array([key[i] == 'ja' for i in ids]); pc = lambda d, s=100: '[%+.*f, %+.*f]' % (1 if s == 100 else 3, s * np.percentile(d, 2.5), 1 if s == 100 else 3, s * np.percentile(d, 97.5))
    print('\n== %s: %d questions, %d Ja' % (name, len(ids), y.sum()))
    for a in ARM:
        x = fr(a, ids); z = [p[i] for p in A[a] for i in ids]; print('   %-13s right %5.1f%% | on Ja %5.1f%%, on Nej %5.1f%% | answered %5.1f%% | says Ja %5.1f%% | read-out ranking %.3f' % (a, 100 * x.mean(), 100 * x[y].mean(), 100 * x[~y].mean(), 100 * np.mean([v is not None for v in z]), 100 * np.mean([v == 'ja' for v in z if v]), C(q[a], ids).mean()))
    for a, b in pairs:
        o = []
        for m in (0., .5): d = fr(a, ids, m) - fr(b, ids, m); o.append('%+.1f %s' % (100 * d.mean(), pc((W @ d) / W.sum(1))))
        D = C(q[a], ids) - C(q[b], ids); r = [w[y] @ D @ w[~y] / w[y].sum() / w[~y].sum() for w in W]; print('   %s minus %s: right %s | missing as half %s | ranking %+.3f %s' % (a, b, *o, D.mean(), pc(r, 1)))
P = [('found', 'base'), ('found', 'unrelated'), ('unrelated', 'base'), ('cited', 'base'), ('cited', 'unrelated'), ('cited', 'found')]
show(ALL, 'HEADLINE 1, search: all', P[:3]); show(has, 'HEADLINE 2, upper bound: questions with a cited text we hold', P)
both = [i for i in has if {'ruling'} < {a for a, _ in used['cited'][i]}]; show(both, 'NEW SOURCES: a cited ruling and at least one other kind of text', [('cited', 'cited_rulings'), ('cited_rulings', 'base'), ('cited', 'base')])
new = [i for i in has if 'ruling' not in {a for a, _ in used['cited'][i]}]; show(new, 'exploratory, only new kinds of text', [('cited', 'base')])
for k in ('ruling', 'guidance', 'bill', 'eu'): show(kinds(k), 'exploratory, a cited %s among the texts' % k, [('cited', 'base')])
hit = [i for i in has if {tuple(x) for x in used['found'][i]} & {tuple(x) for x in used['cited'][i]}]; show(hit, 'exploratory, search found at least one cited text', P[:2] + [('cited', 'base')]); show([i for i in has if i not in set(hit)], 'exploratory, search found none of the cited texts', P[:2] + [('cited', 'base')])
