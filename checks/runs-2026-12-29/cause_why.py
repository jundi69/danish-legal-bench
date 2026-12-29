"""Exploratory look at the cause tests (after the read rule): does the full reasoning give the answer away, and who gains from practice text and rulings?"""
import json, re, sys
import numpy as np
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
S = '.pod/smoke/score/'; O = sys.argv[1].rstrip('/') + '/results/cause-'
it = {r['id']: r for r in L(S + 'rulings_items.jsonl')}; key = {i: r['outcome_class'] for i, r in it.items()}
P = {k: {r['id']: r['user'] for r in L(S + 'cause_%s.jsonl' % k)} for k in ('base', 'practice', 'reasoning', 'rulings')}
A = {k: [{r['id']: r for r in L(O + '%s-s%d/qwen3.5-9b.jsonl' % (k, s))} for s in (1, 2, 3)] for k in P}
fr = lambda k, i: np.mean([(p[i]['answer'] or '').lower() == key[i] for p in A[k]])
ja = lambda k, ids: 100 * np.mean([(p[i]['answer'] or '').lower() == 'ja' for p in A[k] for i in ids])
def extra(k, i):  # what the prompt holds beyond the base prompt
    b, x = P['base'][i], P[k][i]; n = b.rindex('\nSpørgsmål: '); return x[n:len(x) - (len(b) - n)]
words = lambda t: set(re.findall(r'[a-zæøå]{3,}', t.lower()))
CON = re.compile(r'(opfattelse|finder|konkludere\w*|vurdering|herefter|derfor|dermed|således|på baggrund|sammenfattende)', re.I)
def ending(i):  # a closing sentence that draws a conclusion, or one that repeats most of the question
    s = [x for x in re.split(r'(?<=[.!?])\s+|\n+', extra('reasoning', i).strip()) if len(x) > 25]; q = words(it[i]['question'])
    hits = [x for x in s if CON.search(x) and len(words(x) & q) / max(1, len(q)) >= .4]
    return bool(hits)
def row(name, ids, ks):
    ids = list(ids)
    if len(ids) >= 10: print('%-66s %4d | ' % (name, len(ids)) + ' | '.join('%s %.1f%%' % (k, 100 * np.mean([fr(k, i) for i in ids])) for k in ks))
ids = list(it); rs = [i for i in ids if extra('reasoning', i).strip()]
row('all', ids, ('base', 'practice', 'reasoning')); print('questions with reasoning text', len(rs))
yes = [i for i in rs if ending(i)]; row('reasoning holds a sentence that concludes on the question', yes, ('base', 'practice', 'reasoning')); row('no such sentence found', [i for i in rs if i not in set(yes)], ('base', 'practice', 'reasoning'))
for k, sub in (('practice', [i for i in ids if P['practice'][i] != P['base'][i]]), ('rulings', list(P['rulings']))):
    print('\n' + k); n = np.array([len(extra(k, i)) for i in sub]); q = np.quantile(n, [1/3, 2/3])
    for nm, m in (('shortest third of the added text', n <= q[0]), ('middle third', (n > q[0]) & (n <= q[1])), ('longest third', n > q[1])): row(nm, [i for i, z in zip(sub, m) if z], ('base', k))
    for c in ('ja', 'nej'): row('answer is ' + c, [i for i in sub if key[i] == c], ('base', k))
    print('says Ja: base %.1f%%, with added text %.1f%%' % (ja('base', sub), ja(k, sub)))
    d = np.array([fr(k, i) - fr('base', i) for i in sub]); print('questions that move up by a third or more %d, down %d, unchanged %d' % ((d > .3).sum(), (d < -.3).sum(), (abs(d) < .3).sum()))
b = np.array([fr('base', i) for i in ids]); r = np.array([fr('reasoning', i) for i in ids])
print('\nbase: wrong in all three passes %d, right in all three %d; of the always-wrong, right with the reasoning %.1f%%' % ((b == 0).sum(), (b == 1).sum(), 100 * r[b == 0].mean()))
