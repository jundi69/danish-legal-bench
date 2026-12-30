"""Tax bills with their notes from Danish Dynaword's retsinformationdk subset, cut into passages. Writes .pod/sources/bills.jsonl
(one row per passage) and laws.jsonl (act number and date per title, to find the bill behind "lov nr. 1835 af 8. december 2020")."""
import json, re, collections
import pyarrow.parquet as pq
MON = {m: i + 1 for i, m in enumerate('januar februar marts april maj juni juli august september oktober november december'.split())}
def day(s):
    m = re.search(r'(\d{1,2})\.?\s*(' + '|'.join(MON) + r')\s*(\d{4})', s, re.I); return '%s-%02d-%02d' % (m[3], MON[m[2].lower()], int(m[1])) if m else None
TITLE = re.compile(r'(?:Forslag til\s*)?((?:Lov|lov) om [^\n]{10,600})')
key = lambda t: re.sub(r'\W+', '', re.sub(r'^forslag til\s*', '', t.lower()))[:160]
bills, laws, skm = [], [], {}
p = pq.ParquetFile('.pod/sources/dynaword/data/retsinformationdk/data.parquet')
for b in p.iter_batches(400, columns=['id', 'text', 'created']):
    for i, t, c in zip(*[b.column(x).to_pylist() for x in ('id', 'text', 'created')]):
        h = t[:1500]; m = re.search(r'\bL[SF]F\s*(\d+)', h[:60]); ti = TITLE.search(h)
        if re.search(r'emærkninger til (?:lov)?forslag', t) and re.search(r'(?:Fremsat|fremsat)', h) and re.search(r'skattemin|Skattemin', h):
            bills.append({'id': i, 'number': int(m[1]) if m else None, 'date': day(h[h.lower().find('fremsat'):]) or c[:10], 'title': ti[1].strip() if ti else h[:200], 'text': t[re.search(r'emærkninger til (?:lov)?forslag', t).start() - 1:]})
        elif ti and 'skat' in t[:4000].lower() + 'x' and 'Fremsat' not in h: laws.append({'id': i, 'date': c[:10], 'title': ti[1].strip(), 'head': h[:200]})
        for s in re.findall(r'SKM\s?(\d{4})\.(\d+)', h[:300]): skm.setdefault('%s.%s' % s, i)
def cut(t, size=1400):
    out, cur = [], ''
    for para in re.split(r'\n\s*\n', t):
        para = re.sub(r'\s+', ' ', para).strip()
        if not para: continue
        if cur and (len(cur) + len(para) > size or re.match(r'\W*Til (?:§|nr)', para)): out.append(cur); cur = ''
        while len(para) > size: j = para.rfind('. ', 0, size) + 1 or size; out.append((cur + ' ' + para[:j]).strip()); cur = ''; para = para[j:].strip()
        cur = (cur + ' ' + para).strip()
    return out + [cur] if cur else out
n = 0
with open('.pod/sources/bills.jsonl', 'w', encoding='utf-8', newline='\n') as f:
    for b in bills:
        for k, x in enumerate(cut(b['text'])):
            if len(x) >= 200: f.write(json.dumps({'bill': b['id'], 'number': b['number'], 'date': b['date'], 'title': b['title'][:300], 'part': k, 'text': x}, ensure_ascii=False) + '\n'); n += 1
json.dump({'laws': laws, 'skm': skm}, open('.pod/sources/laws.json', 'w', encoding='utf-8'), ensure_ascii=False)
print('tax bills with notes', len(bills), '| with a number', sum(b['number'] is not None for b in bills), '| passages', n, '| acts', len(laws), '| SKM numbers in a heading', len(skm))
print(sorted(collections.Counter(b['date'][:4] for b in bills).items()))
