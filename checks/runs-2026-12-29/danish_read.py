"""Read the cause tests and the Danish models by the rules fixed on 27 and 28 December, before the run.
    python .pod/smoke/score/danish_read.py <unpacked out folder>      (repo root, legal-train venv)
Ranges: 2,000 redraws of whole rulings, seed 0. A missing answer is wrong as scored; beside it, counted as half right."""
import glob, json, os, re, sys
import numpy as np
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
S = '.pod/smoke/score/'; O = sys.argv[1].rstrip('/') + '/'
items = {r['id']: r for r in L(S + 'rulings_items.jsonl')}; key = {i: r['outcome_class'] for i, r in items.items()}; ALL = list(items)
four = [r['id'] for r in L(S + 'danish_4k.jsonl')]; eight = [r['id'] for r in L(S + 'danish_8k.jsonl')]; clean = set(json.load(open('.pod/clean_ids_249.json')))
base_p = {r['id']: r['user'] for r in L(S + 'cause_base.jsonl')}
N = {'base': 358, 'practice': 358, 'reasoning': 358, 'rulings': 203}
stages = open(O + 'stages.txt', encoding='utf-8').read() if os.path.exists(O + 'stages.txt') else ''
dropped = {m for m in re.findall(r'danish-greedy (\S+): requests dropped', stages)}
def passes(run, name, n):
    out = []
    for s in ('-s1', '-s2', '-s3', ''):
        for f in glob.glob(O + 'results/%s%s/%s.jsonl' % (run, s, name)):
            p = {r['id']: r for r in L(f)}
            if len(p) != n or any('error' in r for r in p.values()): print('   NOT SCORED: %s has %d of %d rows, %d errors' % (f, len(p), n, sum('error' in r for r in p.values()))); continue
            assert all(key[i] == r['key'].lower() for i, r in p.items()); out.append({i: (r['answer'] or '').lower() or None for i, r in p.items()})
    return out
def frac(ps, ids, miss=0.0): return np.array([np.mean([miss if p[i] is None else float(p[i] == key[i]) for p in ps]) for i in ids])
def votes(ps, ids): return {i: (lambda a: np.mean([x == 'ja' for x in a]) if a else .5)([p[i] for p in ps if p[i]]) for i in ids}
def auc(v, ids):
    p, n = np.array([v[i] for i in ids if key[i] == 'ja'], float), np.array([v[i] for i in ids if key[i] == 'nej'], float)
    return float(((p[:, None] > n) + .5 * (p[:, None] == n)).mean())
def W(ids, seed=0):
    g = np.unique([items[i]['source_eli'] for i in ids], return_inverse=True)[1]; k = g.max() + 1; rng = np.random.default_rng(seed)
    return np.array([np.bincount(rng.integers(0, k, k), minlength=k)[g] for _ in range(2000)], float)
def rng_of(d): return '[%+.1f, %+.1f]' % tuple(100 * np.percentile(d, [2.5, 97.5]))
def mean_range(x, w): return 100 * x.mean(), (w @ x) / w.sum(1)
def hit(x, ids, w=None):  # mean of the Ja and the Nej hit rate
    y = np.array([key[i] == 'ja' for i in ids])
    if w is None: return (x[y].mean() + x[~y].mean()) / 2
    return ((w[:, y] @ x[y]) / w[:, y].sum(1) + (w[:, ~y] @ x[~y]) / w[:, ~y].sum(1)) / 2
def readout(name, sets=None):
    f = O + 'readout/%s/untuned.jsonl' % name
    return {(r['set'], r['id']): r['lp_ja'] - r['lp_nej'] for r in L(f)} if os.path.exists(f) else {}
q = readout('qwen3.5-9b'); g = auc({i: round(8 * q[('base', i)]) for i in ALL}, ALL) if q else 0
print('GATE untuned 9B read-out ranking on cause_base: %.3f (must be 0.624)  %s' % (g, 'PASS' if abs(g - .624) < .006 else 'FAIL'))
print('Mimir files with dropped requests, not scored:', sorted(dropped) or 'none')
def line(name, ps, ids, w):
    x, h = frac(ps, ids), frac(ps, ids, .5); m, d = mean_range(x, w); a = [p[i] for p in ps for i in ids]; said = [z for z in a if z]
    hr = hit(x, ids, w)
    print('   %-24s right %5.1f%% %s | mean of hit rates %5.1f%% %s | missing as half %5.1f%% | answered %5.1f%% | says Ja %5.1f%% | vote ranking %.3f' % (name, m, rng_of(d).replace('+', ''), 100 * hit(x, ids), rng_of(hr).replace('+', ''), 100 * h.mean(), 100 * len(said) / len(a), 100 * np.mean([z == 'ja' for z in said]) if said else 0, auc(votes(ps, ids), ids)))
def gap(a, b, ids, w, what):
    for miss, t in ((0., 'as scored'), (.5, 'missing as half')):
        x = frac(a, ids, miss) - frac(b, ids, miss); m, d = mean_range(x, w); print('   %s, %s: %+.1f %s' % (what, t, m, rng_of(d)))
C = {k: passes('cause-' + k, 'qwen3.5-9b', n) for k, n in N.items()}
print('\n== CAUSE TESTS, untuned 9B, passes:', {k: len(v) for k, v in C.items()})
def changed(k): return [r['id'] for r in L(S + 'cause_%s.jsonl' % k) if r['user'] != base_p[r['id']]]
withp = changed('practice'); print('questions with practice text', len(withp))
for ids, t in ((withp, 'HEADLINE A: the %d questions with practice text' % len(withp)), ([i for i in withp if i in clean], 'of these, those among the 249 of the look-up tables'), (ALL, 'all 358')):
    w = W(ids); print('\n' + t, len(ids))
    for k in ('base', 'practice', 'reasoning'):
        if C[k]: line(k, C[k], ids, w)
    for k in ('practice', 'reasoning'):
        if C[k] and C['base']: gap(C[k], C['base'], ids, w, k + ' minus base')
R = [r['id'] for r in L(S + 'cause_rulings.jsonl')]; w = W(R); print('\nTEST B: the %d questions with an earlier ruling we hold' % len(R))
for k in ('base', 'rulings'):
    if C[k]: line(k, C[k], R, w)
if C['rulings'] and C['base']: gap(C['rulings'], C['base'], R, w, 'rulings minus base')
if q: print('\nforced read-out ranking:', {k: round(auc({i: q[(k, i)] for i in s}, s), 3) for k, s in (('base', withp), ('practice', withp), ('reasoning', withp), ('rulings', R))}, '| base on the 203: %.3f' % auc({i: q[('base', i)] for i in R}, R))
M = ['munin-qwen3.5-9B', 'munin-apertus-8b', 'munin-ministral3-8B', 'DFM-Mimir-v1.8', 'DFM-Mimir-v1.5', 'DFM-Mimir', 'DFM-Mimir-v1.8-Mini', 'DFM-Mimir-v1.5-Micro']
D = {'untuned 9B': C['base']}
for m in M:
    if 'Mimir' in m:
        if m in dropped: continue
        f = O + 'results/danish-greedy/%s.jsonl' % m
        D[m] = passes('danish-greedy', m, len(L(f))) if os.path.exists(f) and len(L(f)) in (232, 346) else []
        if os.path.exists(f) and not D[m]: print('   NOT SCORED:', m, len(L(f)), 'rows')
    else: D[m] = passes('danish', m, 358)
for ids, t, keep in ((four, 'HEADLINE: the 232 shared questions', lambda m: True), ([i for i in four if i in clean], 'of the 232, those among the 249 of the look-up tables', lambda m: True), (ALL, 'all 358, models that can hold them', lambda m: 'Mimir' not in m), (eight, 'the 346 that fit 8,192 (Mimir beyond its trained length)', lambda m: True)):
    w = W(ids); print('\n== DANISH MODELS,', t, len(ids), '| always answering Nej gives %.1f%%' % (100 * np.mean([key[i] == 'nej' for i in ids])))
    ok = [m for m in D if D[m] and keep(m) and all(i in D[m][0] for i in ids)]
    for m in ok: line(m, D[m], ids, w)
    for m in ok[1:]: gap(D[m], D['untuned 9B'], ids, w, m + ' minus untuned 9B')
print('\nforced read-out ranking on the 232 | on the 346')
for m in ['qwen3.5-9b'] + M:
    r = {i: v for (s, i), v in readout(m).items() if s in ('base', '8k')}
    if r and not all(i in r for i in eight): print('   %-24s incomplete read-out, not scored: %d questions' % (m, len(r))); continue
    if r: print('   %-24s %.3f | %.3f' % (m, auc(r, four), auc(r, eight)))
