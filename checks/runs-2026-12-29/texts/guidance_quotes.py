"""Passages of the tax agency's guidance as quoted in published rulings we hold (the guidance site itself is not crawled).
Writes .pod/sources/guidance.jsonl: section number, quoted text, the ruling it stands in and the last day that ruling can have been decided."""
import json, re, sqlite3, sys, zlib, collections
sys.path.insert(0, '.')
from danish_tax_rulings.rulings import FILE
NAME = r'(?:[Dd]en [Jj]uridiske [Vv]ejledning|DJV|[Ll]igningsvejledning(?:en)?|LV|[Mm]omsvejledning(?:en)?|[Pp]unktafgiftsvejledning(?:en)?|[Tt]oldvejledning(?:en)?|[Pp]rocesvejledning(?:en)?|[Oo]pkrævningsvejledning(?:en)?|[Jj]uridisk [Vv]ejledning)'
SEC = r'([A-ZÆØÅ]\s?\.(?:\s?[A-ZÆØÅ]\s?\.)?(?:\s?\d+\s?\.?)+)'
M = re.compile(NAME + r'[^\n]{0,60}?(?:afsnit|pkt\.?|punkt|,)?\s*' + SEC)
norm = lambda s: re.sub(r'\s', '', s).strip('.')
QUOTE = re.compile(r'(fremgår|følger|anfør|skrive|citer|beskrev|står|lyder|:\s*["”“»]|:\s*\n|:\s*$)', re.I)
db = sqlite3.connect(FILE.as_uri() + '?mode=ro', uri=True); out = []; seen = set()
for skm, latest, docs, t in db.execute('SELECT skm, latest, documents, text FROM rulings'):
    t = zlib.decompress(t).decode('utf-8')
    if 'ejledning' not in t and 'DJV' not in t: continue
    for m in M.finditer(t):
        near = t[max(0, m.start() - 120):m.end() + 160]
        if not QUOTE.search(near): continue
        rest = t[m.end():m.end() + 2200]; q = re.search(r'["”“»]|:\s', rest[:260])
        if not q: continue
        body = rest[q.end():]; end = re.search(r'["”“«]\s*(?:\n|[A-ZÆØÅ])|\n\s*(?:SKM|SKATs|Skattestyrelsen|Begrundelse|Indstilling|Praksis|Lovgrundlag|Afgørelser)', body[200:])
        body = body[:200 + end.start()] if end else body[:1500]
        body = re.sub(r'\s+', ' ', body).strip()
        if len(body) < 250: continue
        k = (norm(m[1]), body[:120])
        if k in seen: continue
        seen.add(k); out.append({'section': norm(m[1]), 'text': body[:1500], 'skm': skm, 'latest': latest, 'documents': json.loads(docs)})
with open('.pod/sources/guidance.jsonl', 'w', encoding='utf-8', newline='\n') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('quoted passages', len(out), '| sections', len({r['section'] for r in out}), '| rulings', len({r['skm'] for r in out}))
it = [json.loads(l) for l in open('.pod/smoke/score/rulings_items.jsonl', encoding='utf-8')]; by = collections.defaultdict(list)
for r in out: by[r['section']].append(r)
S2 = re.compile(r'(?:vejledning|DJV|LV)[^\n]{0,60}?' + SEC); n = hit = near = 0; ex = []
for r in it:
    s = {norm(x) for x in S2.findall(r.get('reasoning') or '')}
    if not s: continue
    n += 1; ok = lambda g: g['latest'] < r['case_decided'] and r['source_eli'] not in g['documents']
    a = [g for x in s for g in by.get(x, []) if ok(g)]; b = [g for x in s for g in out if ok(g) and (g['section'].startswith(x) or x.startswith(g['section'])) and min(len(x), len(g['section'])) >= 5]
    hit += bool(a); near += bool(b); 
    if a and len(ex) < 4: ex.append((r['id'], a[0]['section'], a[0]['skm'], a[0]['text'][:260]))
print('questions citing a numbered section', n, '| same section quoted in an earlier ruling', hit, '| same or parent/child section', near)
for e in ex: print(e)
