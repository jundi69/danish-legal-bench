"""Keyword search (BM25, Danish stems) over the collected passages: guidance quotes and bill notes. Only texts older than the question."""
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, '.')
from danish_tax_rulings.collection import words
from danish_tax_rulings.rulings import provision_words
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8')]
class Store:
    def __init__(self, kind):
        self.kind = kind; self.rows = L('.pod/sources/%s.jsonl' % {'guidance': 'guidance', 'bill': 'bills'}[kind]); f = Path('.pod/sources/%s_index.npz' % kind)
        self.latest = np.array([r['latest'] if kind == 'guidance' else r['date'] for r in self.rows])
        if not f.exists():
            vocab, D, T, C, ln = {}, [], [], [], []
            for i, r in enumerate(self.rows):
                c = Counter(words((r.get('title') or '') + ' ' + r['text'])); c.update({w: 1 for w in provision_words((r.get('title') or '') + ' ' + r['text'])}); ln.append(sum(c.values()))
                for w, n in c.items(): T.append(vocab.setdefault(w, len(vocab))); D.append(i); C.append(n)
            D, T, C, ln = np.array(D, np.int32), np.array(T, np.int32), np.array(C, np.float32), np.array(ln, np.float32); o = np.argsort(T, kind='stable'); D, T, C = D[o], T[o], C[o]
            start = np.searchsorted(T, np.arange(len(vocab) + 1)); df = np.diff(start); idf = np.log(1 + (len(ln) - df + .5) / (df + .5)); w = idf[T] * C * 2.2 / (C + 1.2 * (.25 + .75 * ln[D] / ln.mean()))
            np.savez(f, D=D, W=w.astype(np.float32), start=start, vocab=np.array(list(vocab)))
        z = np.load(f); self.D, self.W, self.start = z['D'], z['W'], z['start']; self.vocab = {w: i for i, w in enumerate(z['vocab'].tolist())}
    def search(self, query, date, own, k=3, provisions=(), boost=1.0, per=1):
        s = np.zeros(len(self.rows), np.float32)
        for w in set(words(query)): 
            j = self.vocab.get(w)
            if j is not None: a, b = self.start[j], self.start[j + 1]; s[self.D[a:b]] += self.W[a:b]
        for w in provisions:
            j = self.vocab.get(w)
            if j is not None: a, b = self.start[j], self.start[j + 1]; s[self.D[a:b]] += boost * self.W[a:b]
        s[self.latest >= date] = 0; out, seen = [], Counter()
        for i in np.argsort(-s, kind='stable')[:200]:
            r = self.rows[i]
            if s[i] <= 0 or own in r.get('documents', ()): continue
            g = r.get('bill') or r['text'][:200]
            if seen[g] >= (per if self.kind == 'guidance' else 2): continue
            seen[g] += 1; out.append((int(i), float(s[i])))
            if len(out) == k: break
        return out
if __name__ == '__main__':
    import time
    for k in ('guidance', 'bill'): t = time.time(); s = Store(k); print(k, len(s.rows), 'passages', len(s.vocab), 'words', round(time.time() - t), 's')
