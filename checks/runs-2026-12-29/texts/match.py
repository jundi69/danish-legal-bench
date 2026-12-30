"""Which stored passages does the agency's reasoning quote? Ten words in a row shared with a passage, not found in the prompt's own facts, law or question.
Writes .pod/sources/quoted.json: question id -> list of [kind, passage key, shared ten-word runs]."""
import collections, glob, html, json, re, sys
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8')]
W = lambda t: re.findall(r'[a-zæøå0-9]+', t.lower()); N = 10
def grams(t): w = W(t); return {hash(tuple(w[i:i + N])) for i in range(len(w) - N + 1)}
SRC, OUT = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('.pod/smoke/score/rulings_items.jsonl', '.pod/sources/quoted.json')
it = L(SRC); idx = collections.defaultdict(list); total = {}
for r in it:
    g = grams(r.get('reasoning') or '') - grams(r['context']) - grams(r.get('rules') or '') - grams(r['question']); total[r['id']] = len(g)
    for x in g: idx[x].append(r['id'])
hit = collections.defaultdict(list); cover = collections.defaultdict(set); date = {r['id']: r['case_decided'] for r in it}; own = {r['id']: r['source_eli'] for r in it}
def add(kind, key, text, latest, docs=()):
    c = collections.defaultdict(set)
    for x in grams(text):
        for q in idx.get(x, ()): c[q].add(x)
    for q, s in c.items():
        if latest < date[q] and own[q] not in docs and len(s) >= 3: hit[q].append([kind, key, len(s)]); cover[q] |= s
for k, r in enumerate(L('.pod/sources/guidance.jsonl')): add('guidance', k, r['text'], r['latest'], r['documents'])
for k, r in enumerate(L('.pod/sources/bills.jsonl')): add('bill', k, r['text'], r['date'])
eu = []
for f in sorted(glob.glob('.pod/sources/eu/*.html')):
    t = open(f, encoding='utf-8').read(); t = html.unescape(re.sub(r'<[^>]+>', '\n', re.sub(r'<style[\s\S]*?</style>', '', t))); c = f.replace('\\', '/').split('/')[-1][:-5]
    d = re.search(r'(\d{1,2})\.\s*(januar|februar|marts|april|maj|juni|juli|august|september|oktober|november|december)\s*(\d{4})', t); y = d[3] if d else '20' + c[3:5]; cur = ''
    for para in [re.sub(r'\s+', ' ', p).strip() for p in re.split(r'\n\s*\n', t)] + ['']:
        if len(cur) + len(para) > 1400 or not para and cur:
            if len(cur) > 200 and len(eu) >= 0: eu.append({'celex': c, 'date': y + '-12-31', 'text': cur[:1500]})
            cur = ''
        cur = (cur + ' ' + para).strip()
with open('.pod/sources/eu.jsonl', 'w', encoding='utf-8', newline='\n') as f:
    for r in eu: f.write(json.dumps(r, ensure_ascii=False) + '\n')
for k, r in enumerate(eu): add('eu', k, r['text'], r['date'])
json.dump({q: sorted(v, key=lambda x: -x[2]) for q, v in hit.items()}, open(OUT, 'w'))
kinds = collections.Counter(); [kinds.update({k for k, _, _ in v}) for v in hit.values()]
print('EU passages', len(eu), '| questions with a quoted passage found', len(hit), 'by kind', dict(kinds))
s = [len(cover[q]) / max(1, total[q]) for q in total]; print('share of the reasoning (ten-word runs not already in the prompt) found in the store: mean %.1f%%, over 10%% in %d questions' % (100 * sum(s) / len(s), sum(x > .1 for x in s)))
