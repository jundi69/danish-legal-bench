"""Read the two-arm verdict-only training of 2026-12-29 by the rule fixed on 27 and 28 December, before the run.
    python .pod/smoke/score/verdict_read.py <folder with the read-out files> [gate]      (repo root, legal-train venv)
Ranges: 2,000 redraws (seed 0) of questions, as the rule of 17:19 says, and of whole rulings beside it."""
import glob, json, math, re, sys
from collections import Counter
import numpy as np
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
S = '.pod/smoke/score/'; D = sys.argv[1].rstrip('/') + '/'
raw = {f.replace('\\', '/').split('/')[-1][:-6]: L(f) for f in sorted(glob.glob(D + '*.jsonl'))}
raw = {k: v for k, v in raw.items() if len(v) == 578}
items = {r['id']: r for r in L('items/auto_skat_v5_dyn_sft_train.jsonl') + L(S + 'rulings_items.jsonl')}
P = {'score': [r['id'] for r in L(S + 'verdict_score_prompts.jsonl')], 'old': [r['id'] for r in L(S + 'verdict_old_prompts.jsonl')]}
key = {i: items[i]['outcome_class'] for s in P.values() for i in s}
assert len(P['score']) == 358 and len(P['old']) == 220
for v in raw.values(): assert all(key[r['id']] == r['key'].lower() for r in v)
V = {n: {r['id']: round(8 * (r['lp_ja'] - r['lp_nej'])) for r in v} for n, v in raw.items()}  # steps of 1/8: the model's number format
RAWD = {n: {r['id']: r['lp_ja'] - r['lp_nej'] for r in v} for n, v in raw.items()}
def auc(v, ids):
    p, n = np.array([v[i] for i in ids if key[i] == 'ja'], float), np.array([v[i] for i in ids if key[i] == 'nej'], float)
    return float(((p[:, None] > n) + .5 * (p[:, None] == n)).mean())
u = V['untuned']; g = auc(u, P['score']), auc(u, P['old'])
print('GATE untuned ranking: 358 %.3f (must be 0.624) | 220 %.3f (must be 0.603)  %s' % (*g, 'PASS' if abs(g[0] - .624) < .006 and abs(g[1] - .603) < .006 else 'FAIL'))
if len(sys.argv) > 2: raise SystemExit
words = lambda t: set(re.findall(r'[a-zæøå]{3,}', t.lower()))
pool = {r['id']: r for r in L(S + 'verdict_pool.jsonl')}
def wc(train):
    c = {'ja': Counter(), 'nej': Counter()}; n = Counter()
    for r in train: n[r['outcome_class']] += 1; c[r['outcome_class']].update(words(r['context'] + ' ' + r['question']))
    vocab = {w for x in c.values() for w, k in x.items() if k >= 3}
    return {i: sum(math.log((c['ja'][w] + 1) / (n['ja'] + 2)) - math.log((c['nej'][w] + 1) / (n['nej'] + 2)) for w in words(items[i]['context'] + ' ' + items[i]['question']) & vocab) for i in key}
arm = {n: [pool[r['id']] for r in L(S + 'verdict_train_%s.jsonl' % n)] for n in ('vetted', 'pool')}
for n in arm: V['words, ' + n + ' rows'] = wc(arm[n])
clean = set(json.load(open('.pod/clean_ids_249.json')))
sets = {'the 358': P['score'], 'the 249 of the look-up tables (no ruling of the 358 is in this training, so they have no role of their own here)': [i for i in P['score'] if i in clean], 'the 220 older': P['old']}
A, B = 'vetted-pass3', 'pool-pass1'
pairs = [(A, 'untuned'), (B, 'untuned'), (B, A), (A, 'words, vetted rows'), (B, 'words, pool rows'), ('vetted-pass1', 'untuned'), ('vetted-pass2', 'untuned')]
pairs = [p for p in pairs if p[0] in V and p[1] in V]
def redraw(ids, how):
    rng = np.random.default_rng(0); y = np.array([key[i] == 'ja' for i in ids]); m = len(ids)
    names = sorted({x for p in pairs for x in p}); C = {}
    for k in names:
        v = np.array([V[k][i] for i in ids], float); a, b = v[y], v[~y]; C[k] = (a[:, None] > b) + .5 * (a[:, None] == b)
    gid = np.unique([items[i]['source_eli'] for i in ids], return_inverse=True)[1]
    out = {p: [] for p in pairs}; one = {k: [] for k in names}
    for _ in range(2000):
        w = np.bincount(rng.integers(0, m, m), minlength=m) if how == 'questions' else np.bincount(rng.integers(0, gid.max() + 1, gid.max() + 1), minlength=gid.max() + 1)[gid]
        a, b = w[y].astype(float), w[~y].astype(float); r = {k: a @ C[k] @ b / (a.sum() * b.sum()) for k in names}
        for k in names: one[k].append(r[k])
        for p in pairs: out[p].append(r[p[0]] - r[p[1]])
    q = lambda d: '[%+.3f, %+.3f]' % tuple(np.percentile(d, [2.5, 97.5]))
    return {p: q(d) for p, d in out.items()}, {k: q(d) for k, d in one.items()}
for name, ids in sets.items():
    print('\n== %s: %d questions (%d Ja)' % (name, len(ids), sum(key[i] == 'ja' for i in ids)))
    (pq, oq), (pr, _) = redraw(ids, 'questions'), redraw(ids, 'rulings')
    for k in V:
        s = '   ranking %.3f %s  %s' % (auc(V[k], ids), oq.get(k, ''), k)
        if k in RAWD:
            r = np.array([(RAWD[k][i] > 0) == (key[i] == 'ja') for i in ids]); ja = np.array([RAWD[k][i] > 0 for i in ids])
            med = np.median([RAWD[k][i] for i in ids]); r2 = np.mean([(RAWD[k][i] > med) == (key[i] == 'ja') for i in ids])
            s += ' | right %.1f%%, says Ja %.1f%% | right if the upper half is called Ja %.1f%%' % (100 * r.mean(), 100 * ja.mean(), 100 * r2)
        print(s)
    for p in pairs: print('   %s minus %s: %+.3f, redraws of questions %s, of whole rulings %s' % (*p, auc(V[p[0]], ids) - auc(V[p[1]], ids), pq[p], pr[p]))
