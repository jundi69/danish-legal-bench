"""Fit a small classifier on the frozen model's states and read how well it ranks the scoring questions.

    python .pod/smoke/big/probe_fit.py <folder with states.npy, rows.jsonl, meta.json>      (repo root, numpy only)

The classifier is ridge regression on the Ja/Nej label, solved over the training questions (dual form), on states
standardised with the training questions' mean and spread. It is fitted on training questions from rulings that hold
no scoring question. Which view, which layer and how strong the penalty are chosen by five-fold cross-validation on
those training questions, folds split by ruling; the scoring questions play no part in any choice. Then one fit on
all of them, and the 358 scoring questions are ranked once. Read rule: claims ledger, 2026-12-27.
"""
import glob, json, math, random, re, statistics, sys
from collections import Counter
import numpy as np

D = sys.argv[1]
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
meta = json.load(open(D + '/meta.json')); rows = L(D + '/rows.jsonl'); X = np.load(D + '/states.npy', mmap_mode='r')
info = {r['id']: r for r in L('.pod/smoke/score/probe_prompts.jsonl')}
assert X.shape[0] == len(rows) and all(r['id'] in info for r in rows)
print('read %d prompts, skipped %d, not reached %d | states %s by %s | layers kept %s + final' % (len(rows), len(meta['skipped']), meta['not_reached'], list(X.shape), meta['how'], meta['picked']))
clean = set(json.load(open('.pod/clean_ids_249.json')))
y = np.array([r['key'] == 'ja' for r in rows], float)
tr = np.array([i for i, r in enumerate(rows) if r['set'] == 'train' and not info[r['id']]['shares_ruling_with_scoring']])
sc = np.array([i for i, r in enumerate(rows) if r['set'] == 'score'])
sc_ids = [rows[i]['id'] for i in sc]; key = {rows[i]['id']: rows[i]['key'] for i in sc}
print('training questions used %d (Ja %.2f) | scoring questions read %d of 358, clean among them %d' % (len(tr), y[tr].mean(), len(sc), sum(i in clean for i in sc_ids)))
rul = sorted({info[rows[i]['id']]['ruling'] for i in tr}); random.Random(0).shuffle(rul)
fold_of = {r: k % 5 for k, r in enumerate(rul)}; fold = np.array([fold_of[info[rows[i]['id']]['ruling']] for i in tr])


def auc(s, lab):
    s, lab = np.asarray(s, float), np.asarray(lab, bool)
    order = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # ties share the mean rank
        m = s == v
        if m.sum() > 1: r[m] = r[m].mean()
    n1, n0 = lab.sum(), (~lab).sum()
    return (r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def feats(view, layer):
    if view == 'all':  # the three views side by side, at one layer
        return np.concatenate([np.asarray(X[:, v, layer], np.float32) for v in range(X.shape[1])], 1)
    return np.asarray(X[:, view, layer], np.float32)


def fit_scores(F, a, b, pens, labels=y):
    """Ridge on rows a, scores for rows b, one column a penalty. Penalty is relative to the mean of the kernel's diagonal."""
    mu, sd = F[a].mean(0), F[a].std(0) + 1e-6
    A, B = (F[a] - mu) / sd, (F[b] - mu) / sd
    K = (A @ A.T).astype(np.float64); t = labels[a] - labels[a].mean(); d = max(np.trace(K) / len(a), 1e-9)  # a state that is the same for every prompt (the last token's embedding) gives no ranking
    return np.stack([B @ (A.T @ np.linalg.solve(K + p * d * np.eye(len(a)), t)) for p in pens], 1)


PENS = (0.01, 0.1, 1.0, 10.0, 100.0)
names = meta['views']; nl = X.shape[2]
cands = [(v, l) for v in range(X.shape[1]) for l in range(nl)] + [('all', l) for l in range(nl)]
cv = {}
for v, l in cands:
    F = feats(v, l); oof = np.zeros((len(tr), len(PENS)))
    for k in range(5):
        oof[fold == k] = fit_scores(F, tr[fold != k], tr[fold == k], PENS)
    for j, p in enumerate(PENS):
        cv[(v, l, p)] = (auc(oof[:, j], y[tr] == 1), oof[:, j].copy())
    del F
lab = lambda v, l: '%s, %s' % ('three views together' if v == 'all' else names[v], 'final normed layer' if l == nl - 1 else 'token embeddings' if meta['picked'][l] == 0 else 'layer %d' % meta['picked'][l])
print('\ncross-validated ranking quality on the training questions (best penalty per row):')
for v, l in cands:
    best = max(PENS, key=lambda p: cv[(v, l, p)][0])
    print('   %-44s %.3f (penalty %g)' % (lab(v, l), cv[(v, l, best)][0], best))
v, l, p = max(cv, key=lambda k: cv[k][0]); cv_auc, oof = cv[(v, l, p)]
print('\nchosen without the scoring questions: %s, penalty %g, cross-validated ranking quality %.3f' % (lab(v, l), p, cv_auc))
F = feats(v, l)
s = fit_scores(F, tr, sc, (p,))[:, 0]; probe = dict(zip(sc_ids, s))
# cut for Ja against Nej: the out-of-fold cut that gives the best balanced accuracy on the training questions
cuts = np.unique(oof); bal = [((oof[y[tr] == 1] > c).mean() + (oof[y[tr] == 0] <= c).mean()) / 2 for c in cuts]; cut = cuts[int(np.argmax(bal))]
# control: the mean of the token embeddings over the prompt, a plain bag of tokens through the same ridge and folds
bp = max(PENS, key=lambda q: cv[(2, 0, q)][0]); bag = dict(zip(sc_ids, fit_scores(feats(2, 0), tr, sc, (bp,))[:, 0]))
print('control, bag of tokens (%s): cross-validated %.3f at penalty %g' % (lab(2, 0), cv[(2, 0, bp)][0], bp))
assert meta['picked'][0] == 0
rng = np.random.default_rng(0); shuf = y.copy(); shuf[tr] = rng.permutation(y[tr])
s_shuf = fit_scores(F, tr, sc, (p,), shuf)[:, 0]

# what the same questions get from other sources
W8 = '.pod/smoke/score/result_warm8/unpack/out/results/think-rules-off-s%d/model.jsonl'
def said(r):
    if not r['answered']: return None
    return r['key'] if r['reward'] == 1 else ('nej' if r['key'] == 'ja' else 'ja')
ps = [{r['id']: r for r in L(W8 % n)} for n in (1, 2, 3)]
votes = {}
for i in sc_ids:
    a = [said(r[i]) for r in ps if said(r[i])]; votes[i] = sum(x == 'ja' for x in a) / max(1, len(a))
forced = {rows[i]['id']: rows[i]['lp_ja'] - rows[i]['lp_nej'] for i in sc}
opening = {rows[i]['id']: rows[i]['lp_open_ja'] - rows[i]['lp_open_nej'] for i in sc}
items = {r['id']: r for f in ('.pod/smoke/score/rulings_items.jsonl', 'items/auto_skat_v6_sft_train.jsonl', 'items/auto_skat_v6_more_train.jsonl') for r in L(f)}
toks = lambda r: set(re.findall(r'[a-zæøå]{3,}', (r['context'] + ' ' + r['question']).lower()))
cnt = {'ja': Counter(), 'nej': Counter()}; n = Counter()
for i in tr:
    r = items[rows[i]['id']]; n[r['outcome_class']] += 1; cnt[r['outcome_class']].update(toks(r))
vocab = {w for c in cnt.values() for w, k in c.items() if k >= 3}
words = {i: sum(math.log((cnt['ja'][w] + 1) / (n['ja'] + 2)) - math.log((cnt['nej'][w] + 1) / (n['nej'] + 2)) for w in toks(items[i]) & vocab) for i in sc_ids}
dec = [i for i in sc_ids if votes[i] != 0.5]
print('\nare the states read at the right place? same answer as the sampled majority (on %d questions with a majority): first word it would write %.0f%%, forced read-out %.0f%% | first word says Ja on %.0f%%, sampled majority on %.0f%%' % (
    len(dec), 100 * statistics.fmean((opening[i] > 0) == (votes[i] > 0.5) for i in dec), 100 * statistics.fmean((forced[i] > 0) == (votes[i] > 0.5) for i in dec),
    100 * statistics.fmean(opening[i] > 0 for i in dec), 100 * statistics.fmean(votes[i] > 0.5 for i in dec)))
def rank(d):
    o = sorted(sc_ids, key=lambda i: d[i]); return {i: k for k, i in enumerate(o)}
rp, rw = rank(probe), rank(words); both = {i: rp[i] + rw[i] for i in sc_ids}
A = lambda d, sub: auc([d[i] for i in sub], [key[i] == 'ja' for i in sub])
cl = [i for i in sc_ids if i in clean]
random.seed(0)
def boot(f, sub):
    v = sorted(f([random.choice(sub) for _ in sub]) for _ in range(2000)); return v[50], v[1949]
print('\nranking quality on the scoring questions (0.5 is a coin) | all read | the clean ones')
for name, d in (('probe on the frozen model', probe), ('the model\'s sampled answers, 3 passes', votes), ('forced read-out after "Svar:"', forced), ('first word it would write', opening),
                ('word counting', words), ('bag of tokens through the same fit (control)', bag), ('probe and word counting together', both), ('probe fitted on shuffled labels (control)', dict(zip(sc_ids, s_shuf)))):
    print('   %-42s %.3f [%.3f, %.3f] | %.3f [%.3f, %.3f]' % (name, A(d, sc_ids), *boot(lambda sub: A(d, sub), sc_ids), A(d, cl), *boot(lambda sub: A(d, sub), cl)))
for name, sub in (('all read', sc_ids), ('clean', cl)):
    for other, d in (('sampled answers', votes), ('word counting', words), ('bag of tokens', bag)):
        print('   probe minus %s, %s: %+.3f [%+.3f, %+.3f]' % (other, name, A(probe, sub) - A(d, sub), *boot(lambda s2: A(probe, s2) - A(d, s2), sub)))
acc = lambda sub: 100 * statistics.fmean((probe[i] > cut) == (key[i] == 'ja') for i in sub)
maj = lambda sub: 100 * statistics.fmean((votes[i] > 0.5) == (key[i] == 'ja') for i in sub)
print('\nright answers with the cut set on training questions: probe %.1f%% [%.1f, %.1f] (says Ja on %.0f%%) | sampled majority %.1f%% | probe minus sampled %+.1f [%+.1f, %+.1f] | on the clean ones: probe %.1f%%, sampled %.1f%%' % (
    acc(sc_ids), *boot(acc, sc_ids), 100 * statistics.fmean(probe[i] > cut for i in sc_ids), maj(sc_ids), acc(sc_ids) - maj(sc_ids), *boot(lambda s2: acc(s2) - maj(s2), sc_ids), acc(cl), maj(cl)))
json.dump({'chosen': lab(v, l), 'penalty': p, 'cv_auc': cv_auc, 'cut': float(cut), 'scores': {i: float(probe[i]) for i in sc_ids}}, open(D + '/probe_scores.json', 'w'))
