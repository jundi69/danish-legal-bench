"""Build the collection of earlier rulings behind the ruling tools (danish_tax_rulings/rulings.py).

    python tools/build_rulings.py

One record per SKM number, from two sources on disk, no network:
- the Skatterådet rulings harvested from Retsinformation (data/index.jsonl, data/raw, data/text). The SKM number stands
  in the document's header line ("Skatterådsmøde <date> - SKM2025.408.SR") or just before the first question;
- Danish Dynaword's tax subset (data/dynaword_skat): rulings, judgments and agency notices from skat.dk, 2001-2020.
Where both hold a number, Retsinformation's copy is used, since it has a decision date.

Dates decide what a question may see, so an uncertain date is always read as the later one. Retsinformation's signing
date and the date in the header line disagree in some documents: the later of the two counts, unless it falls after the
SKM year, which is impossible. When several documents carry one SKM number, the latest date among them counts, and every
document is remembered as a source, so none of them can be shown to a question made from another. The text is the first
published document's; texts are never merged. A document with no date, and every Dynaword record, has its SKM year only.

A Retsinformation document without an SKM number is left out: it cannot be cited or asked for. But such a document can be
a second publication of a ruling that has one, and questions are made from it too (2015/10872 is SKM2015.18.SR, dated ten
months later). Where its text is a held ruling's, it is added to that record's sources, and the later date counts.

The summary is the first 2,000 characters, without the header line: the resumé, then the questions asked. On 300
training questions (the sample of tools/rulings_recall.py, query = the question, mean over questions) the search found
51.7% of the cited rulings in its first 40 with this against 42.7% with the resumé alone (2026-12-25). Dynaword has no titles.

What the search needs is worked out here too and stored in the file: see `index` and danish_tax_rulings/rulings.py. On the
1,076 training questions outside the look-up test, 594 of them with a visible cited ruling (query = the question, mean over
questions), it found 31.8% of the cited rulings in its first 5 and 44.3% in its first 10, against 27.7% and 35.0% with title and
summary alone; it was the best of six variants on those questions (2026-12-25).
The file must be built with the snowballstemmer version of the machine that searches; the reader checks.

The output holds text whose publication is undecided, so it must be a path git ignores; the script checks. Needs pyarrow.
"""
import argparse
import array
import json
import os
import re
import sqlite3
import subprocess
import sys
import zlib
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from danish_tax_rulings.collection import B, K1, words  # noqa: E402
from danish_tax_rulings.rulings import FILE, SKM, VERSION, cited_rulings, provision_words  # noqa: E402

SUMMARY = 2000
MONTHS = 'januar februar marts april maj juni juli august september oktober november december'.split()
HEADER_DATE = re.compile(rf'Skatterådsmøde\s*(?:den\s*)?(\d{{1,2}})\.?\s*({"|".join(MONTHS)})\s*(\d{{4}})')
GROUPS = {'SR': 'SR', 'LSR': 'LSR', 'HR': 'court', 'ØLR': 'court', 'VLR': 'court', 'BR': 'court', 'SHR': 'court'}


def own_number(body):
    """The (year, number) a Retsinformation document gives itself, or None. `body` is its text on one line."""
    m = (re.search(r'Skatterådsmøde.{0,45}?(SKM[^A-Za-z]{4,14}SR)', body)
         or re.search(r'(SKM[^A-Za-z]{4,14}SR)\s*[-–.]?\s*(?:\([^)]*\)\s*)?Skatterådsmøde', body))
    found = SKM.search(m[1]) if m else None
    if not found:  # the last number before the first question that closes a sentence or stands after the meeting
        first = body.find('Spørgsmål', 150)
        for g in re.finditer(r'(SKM\s?\d{4}\s*[.:]\s*\d{1,4}\s*\.?\s*SR)(?=(.{0,60}?)Spørgsmål)', body[:first + 12] if first > 0 else ''):
            if re.search(r'[.)\d]\s*[-–]?\s*$|møde', body[max(0, g.start() - 45):g.start()]):
                found = SKM.search(g[1])
    return (int(found[1]), int(found[2])) if found else None


def decided(signed, body, year):
    """The latest decision date the document supports, '' if it has none. `year` is its SKM year."""
    dates = [signed] if signed else []
    m = HEADER_DATE.search(body[:6000])
    if m:
        dates.append(f'{m[3]}-{MONTHS.index(m[2]) + 1:02d}-{int(m[1]):02d}')
    return max((d for d in dates if d[:4] <= str(year)), default='')


def summary(text):
    return '\n'.join(l for l in text.split('\n') if not l.startswith('Skatterådsmøde'))[:SUMMARY].strip()


def merge(docs):
    """One record from the Retsinformation documents that carry the same SKM number."""
    first = min(docs, key=lambda d: (d['published'], d['document']))
    dates = [d['decided'] for d in docs]
    return {**first, 'decided': max(dates) if all(dates) else '', 'documents': [d['document'] for d in docs]}


def letters(text):
    return re.sub(r'[\W_]+', '', text).lower()


def same_text(a, b):
    """Whether two documents, as `letters`, are one ruling: at least nine in ten of 40 passages spread over `a` stand in `b`, and the
    lengths differ by less than a fifth. A follow-up ruling to the same taxpayer repeats facts but fails this."""
    if not a or not 0.8 < len(a) / max(len(b), 1) < 1.25:
        return False
    step = max(1, len(a) // 40)
    passages = [a[i:i + 40] for i in range(0, len(a), step)]
    return sum(p in b for p in passages) >= 0.9 * len(passages)


def add_republished(records, numberless):
    """Tie each document without a number to the record that holds the same text. Returns the pairs."""
    pairs, numberless = [], [{**d, 'letters': letters(d['text'])} for d in numberless]
    for r in records:
        held = letters(r['text'])
        for d in numberless:
            if same_text(d['letters'], held):
                r['documents'].append(d['eli'])
                r['decided'] = max(r['decided'], decided(d['signed'], d['body'], r['year'])) if r['decided'] else ''
                pairs.append((d['eli'], r['skm']))
    return pairs


def retsinformation(root):
    """(records, facts to report)"""
    by_number, none, titles = {}, [], {}
    rows = {r['eli']: r for r in map(json.loads, open(root / 'data/index.jsonl', encoding='utf-8'))}
    for r in rows.values():
        if not r.get('kept') or r['authority'] != 'Skatterådet':
            continue
        stem = r['eli'][4:].replace('/', '_')
        raw = (root / f'data/raw/{stem}.xml').read_text(encoding='utf-8').partition('</Meta>')[2]
        body = re.sub(r'\s+', ' ', re.sub('<[^>]+>', ' ', raw)).strip()
        path = root / f'data/text/{stem}.txt'
        text = path.read_text(encoding='utf-8').partition('\n')[2].strip() if path.exists() else body
        key = own_number(body)
        if not key:
            none.append({'eli': r['eli'], 'signed': r['signed'], 'body': body, 'text': text})
            continue
        titles.setdefault(key, set()).add(r['title'].removeprefix('Bindende svar - ').lower().replace('–', '-'))
        by_number.setdefault(key, []).append({
            'document': r['eli'], 'published': r['published'], 'skm': f'SKM{key[0]}.{key[1]}.SR', 'year': key[0], 'number': key[1], 'authority': 'SR',
            'decided': decided(r['signed'], body, key[0]), 'title': r['title'].strip(), 'summary': summary(text), 'text': text})
    records = [merge(d) for d in by_number.values()]
    facts = {'documents without an SKM number, left out': len(none), 'numbers on several documents': sum(len(d) > 1 for d in by_number.values()),
             'of them with different titles': sorted(f'SKM{k[0]}.{k[1]}' for k, t in titles.items() if len(t) > 1),
             'documents without a number tied to a ruling with the same text': add_republished(records, none)}
    return records, facts


def dynaword(root, held):
    """Records for the numbers that are not `held` already, read in batches to keep memory low."""
    import pyarrow.parquet as pq  # here, so the rest can be tested where pyarrow is not installed
    for batch in pq.ParquetFile(root / 'data/dynaword_skat/data/skat/data.parquet').iter_batches(500, columns=['id', 'text']):
        for r in batch.to_pylist():
            m = re.fullmatch(r'skat_SKM(\d{4})\.(\d+)\.(\w+)', r['id'])
            skm = f'SKM{m[1]}.{int(m[2])}.{m[3]}' if m else None
            if m and skm not in held:
                yield {'skm': skm, 'year': int(m[1]), 'number': int(m[2]), 'authority': m[3], 'decided': '', 'title': '',
                       'summary': summary(r['text']), 'text': r['text'], 'documents': [f'skm/{m[1]}/{int(m[2])}']}


def index(db):
    """Store what the search reads: per word the rulings that hold it (their places in the order of `skm`) and its weight in
    each, and per ruling the held rulings its text cites. One text in memory at a time; the counts go into flat arrays."""
    place, by_number = {}, {}
    for i, (skm, year, number) in enumerate(db.execute('SELECT skm, year, number FROM rulings ORDER BY skm')):
        place[skm] = i
        by_number.setdefault((year, number), []).append(skm)
    ids, provisions, cites = {}, {}, []
    word, ruling, in_summary, in_all = (array.array('i') for _ in range(4))
    for skm, i in place.items():
        year, number, title, short, text = db.execute('SELECT year, number, title, summary, text FROM rulings WHERE skm = ?', (skm,)).fetchone()
        text = zlib.decompress(text).decode('utf-8')
        a, b = Counter(words(f'{title} {short}')), Counter(words(f'{title} {text}'))
        for w in {**a, **b}:
            word.append(ids.setdefault(w, len(ids)))
            ruling.append(i)
            in_summary.append(a[w])
            in_all.append(b[w])
        for p in provision_words(text):
            provisions.setdefault(p, []).append(i)
        cites.append((json.dumps(sorted(s for key in cited_rulings(text) - {(year, number)} for s in by_number.get(key, ()))), skm))
    n = len(place)
    word, ruling = np.frombuffer(word, np.int32), np.frombuffer(ruling, np.int32)
    weights = np.zeros(len(word), np.float32)
    for tf in (np.frombuffer(in_summary, np.int32), np.frombuffer(in_all, np.int32)):  # the BM25 of collection.bm25_postings
        length = np.bincount(ruling, tf, n)
        df = np.bincount(word[tf > 0], minlength=len(ids))
        norm = (K1 * (1 - B + B * length / length.mean())).astype(np.float32)
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        weights += idf[word] * tf * np.float32(K1 + 1) / (tf + norm[ruling])
    order = np.argsort(word, kind='stable')
    ruling, weights = ruling[order], weights[order].astype(np.float32)
    ends = np.cumsum(np.bincount(word, minlength=len(ids)))
    rarity = lambda df: np.log(1 + (n - df + 0.5) / (df + 0.5))  # noqa: E731
    db.execute('CREATE TABLE postings (word TEXT PRIMARY KEY, ids BLOB, weights BLOB)')
    db.executemany('INSERT INTO postings VALUES (?,?,?)', ((w, ruling[s:e].tobytes(), weights[s:e].tobytes()) for w, s, e in zip(ids, np.r_[0, ends[:-1]], ends)))
    db.executemany('INSERT INTO postings VALUES (?,?,?)', ((p, np.array(d, np.int32).tobytes(), np.full(len(d), rarity(len(d)), np.float32).tobytes())
                                                           for p, d in provisions.items()))
    db.executemany('UPDATE rulings SET cites = ? WHERE skm = ?', cites)
    db.execute('CREATE TABLE meta (stemmer TEXT)')
    db.execute('INSERT INTO meta VALUES (?)', (version('snowballstemmer'),))
    db.execute(f'PRAGMA user_version = {VERSION}')


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix('.part')  # renamed when whole, so the file with the final name is never half a collection
    db = sqlite3.connect(part)
    for table in ('rulings', 'postings', 'meta'):
        db.execute(f'DROP TABLE IF EXISTS {table}')
    db.execute('CREATE TABLE rulings (skm TEXT PRIMARY KEY, year INT, number INT, authority TEXT, decided TEXT, latest TEXT, '
               'title TEXT, summary TEXT, documents TEXT, source TEXT, text BLOB, cites TEXT)')
    for source, r in records:
        db.execute('INSERT INTO rulings VALUES (?,?,?,?,?,?,?,?,?,?,?,NULL)', (
            r['skm'], r['year'], r['number'], r['authority'], r['decided'], r['decided'] or f"{r['year']}-12-31", r['title'], r['summary'],
            json.dumps(r['documents']), source, zlib.compress(r['text'].encode('utf-8'), 9)))
    index(db)
    db.commit()
    db.execute('VACUUM')
    db.close()
    os.replace(part, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(FILE))
    out = Path(ap.parse_args().out).resolve()
    if out.is_relative_to(ROOT) and subprocess.run(['git', 'check-ignore', '-q', str(out)], cwd=ROOT).returncode:
        raise SystemExit(f'{out} is not ignored by git: nothing was written')
    rets, facts = retsinformation(ROOT)
    held = {r['skm'] for r in rets}
    counts = Counter()

    def records():
        while rets:  # let go of each text once written: the index needs the memory
            yield 'retsinformation', rets.pop(0)
        for r in dynaword(ROOT, held):
            yield 'dynaword', r

    def counted():
        for source, r in records():
            counts['source', source] += 1
            counts['authority', GROUPS.get(r['authority'], 'other')] += 1
            counts['year', r['year']] += 1
            counts['date', 'exact' if r['decided'] else 'year only'] += 1
            yield source, r

    write(out, counted())
    for kind in ('source', 'authority', 'date', 'year'):
        print(f'by {kind}:', ', '.join(f'{k} {n}' for (t, k), n in sorted(counts.items(), key=str) if t == kind))
    for k, v in facts.items():
        print(f'{k}: {v}')
    print(f"{sum(n for (t, _), n in counts.items() if t == 'source')} records, {out.stat().st_size / 1e6:.1f} MB: {out}")


if __name__ == '__main__':
    main()
