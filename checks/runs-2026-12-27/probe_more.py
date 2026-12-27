"""Exploratory, after the probe result (not in the read rule): the chosen read-out (after "Svar:", layer 18, penalty 10)
fitted on fewer training labels, and the free combination of sampled votes and word counting on the same 358. Repo root."""
import json, math, random, re, statistics
from collections import Counter
import numpy as np
D = '.pod/smoke/score/result_probe'
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
meta = json.load(open(D + '/meta.json')); rows = L(D + '/rows.jsonl'); X = np.load(D + '/states.npy', mmap_mode='r')
info = {r['id']: r for r in L('.pod/smoke/score/probe_prompts.jsonl')}
y = np.array([r['key'] == 'ja' for r in rows], float)
tr = np.array([i for i, r in enumerate(rows) if r['set'] == 'train' and not info[r['id']]['shares_ruling_with_scoring']])
sc = np.array([i for i, r in enumerate(rows) if r['set'] == 'score']); sc_ids = [rows[i]['id'] for i in sc]; lab = y[sc] == 1
def auc(s, lab):
    s = np.asarray(s, float); o = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1: r[m] = r[m].mean()
    n1, n0 = lab.sum(), (~lab).sum(); return (r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
F = np.asarray(X[:, 1, meta['picked'].index(18)], np.float32)
def fit(a, b, p=10.0):
    mu, sd = F[a].mean(0), F[a].std(0) + 1e-6; A, B = (F[a] - mu) / sd, (F[b] - mu) / sd
    K = (A @ A.T).astype(np.float64); t = y[a] - y[a].mean(); d = np.trace(K) / len(a)
    return B @ (A.T @ np.linalg.solve(K + p * d * np.eye(len(a)), t))
full = fit(tr, sc)
print('all %d training labels: %.3f' % (len(tr), auc(full, lab)))
rul = sorted({info[rows[i]['id']]['ruling'] for i in tr})
for n in (175, 350, 700, 1050):
    out = []
    for seed in range(10):  # whole rulings drawn at random until n questions are in
        r = rul[:]; random.Random(seed).shuffle(r); keep, got = set(), 0
        for x in r:
            if got >= n: break
            keep.add(x); got += sum(info[rows[i]['id']]['ruling'] == x for i in tr)
        a = np.array([i for i in tr if info[rows[i]['id']]['ruling'] in keep]); out.append(auc(fit(a, sc), lab))
    print('about %4d training labels, 10 random draws: mean %.3f, lowest %.3f, highest %.3f' % (n, statistics.fmean(out), min(out), max(out)))

W8 = '.pod/smoke/score/result_warm8/unpack/out/results/think-rules-off-s%d/model.jsonl'
def said(r):
    if not r['answered']: return None
    return r['key'] if r['reward'] == 1 else ('nej' if r['key'] == 'ja' else 'ja')
ps = [{r['id']: r for r in L(W8 % n)} for n in (1, 2, 3)]
votes = np.array([(lambda a: sum(x == 'ja' for x in a) / max(1, len(a)))([said(r[i]) for r in ps if said(r[i])]) for i in sc_ids])
items = {r['id']: r for f in ('.pod/smoke/score/rulings_items.jsonl', 'items/auto_skat_v6_sft_train.jsonl', 'items/auto_skat_v6_more_train.jsonl') for r in L(f)}
toks = lambda r: set(re.findall(r'[a-zæøå]{3,}', (r['context'] + ' ' + r['question']).lower()))
cnt = {'ja': Counter(), 'nej': Counter()}; n = Counter()
for i in tr:
    r = items[rows[i]['id']]; n[r['outcome_class']] += 1; cnt[r['outcome_class']].update(toks(r))
vocab = {w for c in cnt.values() for w, k in c.items() if k >= 3}
words = np.array([sum(math.log((cnt['ja'][w] + 1) / (n['ja'] + 2)) - math.log((cnt['nej'][w] + 1) / (n['nej'] + 2)) for w in toks(items[i]) & vocab) for i in sc_ids])
def rk(s):
    o = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[o] = np.arange(len(s))
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1: r[m] = r[m].mean()
    return r
print('\non the 358: probe %.3f | sampled votes %.3f | word counting %.3f | votes and word counting %.3f | probe and votes %.3f | probe, votes and word counting %.3f' % (
    auc(full, lab), auc(votes, lab), auc(words, lab), auc(rk(votes) + rk(words), lab), auc(rk(full) + rk(votes), lab), auc(rk(full) + rk(votes) + rk(words), lab)))
rng = np.random.default_rng(0); d1, d2 = [], []
for _ in range(2000):
    s = rng.integers(0, len(sc), len(sc))
    if lab[s].all() or not lab[s].any(): continue
    d1.append(auc((rk(votes) + rk(words))[s], lab[s]) - auc(full[s], lab[s])); d2.append(auc((rk(full) + rk(votes))[s], lab[s]) - auc(votes[s], lab[s]))
q = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
print('votes and word counting minus probe: %+.3f [%+.3f, %+.3f] | probe and votes minus votes alone: %+.3f [%+.3f, %+.3f]' % (
    auc(rk(votes) + rk(words), lab) - auc(full, lab), *q(d1), auc(rk(full) + rk(votes), lab) - auc(votes, lab), *q(d2)))
print('probe and votes give the same Ja/Nej side (probe cut at its median) on %.0f%% of questions' % (100 * np.mean((full > np.median(full)) == (votes > 0.5))))
