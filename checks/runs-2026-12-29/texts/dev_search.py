import json, re, sys
sys.path.insert(0, '.'); sys.path.insert(0, '.pod/sources')
from store import Store, L
from danish_tax_rulings.rulings import Rulings, provision_words
it = L('.pod/sources/dev_items.jsonl'); Q = json.load(open('.pod/sources/quoted_dev.json')); G, B, R = Store('guidance'), Store('bill'), Rulings()
heads = lambda r: {p for p in provision_words(' '.join(re.findall(r'(?m)^[^\n]{0,160}', r['rules'])[:60]))}
V = {'question': lambda r: r['question'], 'question + 600 of facts': lambda r: r['question'] + ' ' + r['context'][:600], 'question + 2,000 of facts': lambda r: r['question'] + ' ' + r['context'][:2000], 'question + whole facts': lambda r: r['question'] + ' ' + r['context'][:12000]}
quoted = {k: {r['id']: {x for a, x, _ in Q.get(r['id'], []) if a == k} for r in it} for k in ('guidance', 'bill')}
print('provision words per question, median', sorted(len(heads(r)) for r in it)[150])
for S, k in ((G, 'guidance'), (B, 'bill')):
    sub = [r for r in it if quoted[k][r['id']]]
    for n, q in V.items():
        for b in (0, 1, 3):
            h = [[i for i, _ in S.search(q(r), r['case_decided'], r['source_eli'], 5, heads(r) if b else (), b)] for r in sub]
            print('%-8s %3d questions | %-26s provisions x%d | a quoted passage in the top 3: %4.1f%%, top 5: %4.1f%%' % (k, len(sub), n, b, 100 * sum(bool(set(x[:3]) & quoted[k][r['id']]) for x, r in zip(h, sub)) / len(sub), 100 * sum(bool(set(x) & quoted[k][r['id']]) for x, r in zip(h, sub)) / len(sub)), flush=True)
sub = [r for r in it if R.listed(r)]
for n, q in V.items():
    for p in (0, 1):
        h = [{x['skm'] for x, _ in R.search(q(r) + (' ' + ' '.join(sorted({re.sub(r'^§', '', y) for y in heads(r)})) if p else ''), r['case_decided'], r['source_eli'], 5)} for r in sub]
        print('rulings %3d questions | %-26s with provisions %d | a cited ruling in the top 5: %4.1f%% | share of cited found %4.1f%%' % (len(sub), n, p, 100 * sum(bool(x & set(R.listed(r))) for x, r in zip(h, sub)) / len(sub), 100 * sum(len(x & set(R.listed(r))) / len(R.listed(r)) for x, r in zip(h, sub)) / len(sub)), flush=True)
