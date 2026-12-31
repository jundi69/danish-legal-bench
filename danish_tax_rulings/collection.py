"""The statute collection behind the look-up tools: keyword search, a law's list of sections, and a section's text,
each as the law stood on a given date.

Built by danish_tax_rulings/build_corpus.py from Retsinformation's acts. It holds statute text only: no decisions, no practice,
nothing from the benchmark's own items, so no tool can hand a question its own decision.

Search is BM25 (Robertson and Zaragoza 2009; k1 = 1.5, b = 0.75) over each section's law name, heading and text, on
stemmed words. Word statistics are counted once over all distinct section texts; a search on a date then keeps the sections that the
version in force on that date holds.
"""
import difflib
import json
import re
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import snowballstemmer

from danish_tax_rulings.provisions import ABBREVIATIONS, canon_law, canon_section

ACTS = Path(__file__).resolve().parent.parent / 'data' / 'acts'
K1, B = 1.5, 0.75
PART = 4000  # characters of a section shown per call


_stem = snowballstemmer.stemmer('danish').stemWord
_stems = {}
_stem_lock = threading.Lock()  # the stemmer keeps the word it is working on, so two threads must not use it at once


def words(text):
    """The search's view of a text: lower-case words, each cut to its stem by the Snowball stemmer for Danish. On the
    training questions stemming found 44.7% of the listed provisions in the top 40 against 42.8% for plain words;
    character 4-grams added nothing (2026-12-24). The 1922 spelling of statsskatteloven is left as it is: reading
    "aa" as "å" made its old procedure sections on "Skatteraadet" match the Skatterådet that every question names."""
    out = []
    for w in re.findall(r'[a-zæøå0-9]+', text.lower()):
        if w not in _stems:
            with _stem_lock:
                _stems[w] = _stem(w)
        out.append(_stems[w])
    return out


def bm25_postings(texts):
    """word -> (numbers of the texts that hold it, its BM25 weight in each)."""
    counts = [Counter(words(t)) for t in texts]
    length = np.array([sum(c.values()) for c in counts], dtype=np.float32)
    norm = K1 * (1 - B + B * length / length.mean())
    df = Counter(w for c in counts for w in c)
    n = len(counts)
    posts = {}
    for i, c in enumerate(counts):
        for w, tf in c.items():
            posts.setdefault(w, []).append((i, tf))
    out = {}
    for w, p in posts.items():
        ids = np.fromiter((i for i, _ in p), dtype=np.int32, count=len(p))
        tf = np.fromiter((t for _, t in p), dtype=np.float32, count=len(p))
        idf = np.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
        out[w] = (ids, idf * tf * (K1 + 1) / (tf + norm[ids]))
    return out


def bm25_best(posts, n, query, allowed, k):
    """The k texts that match the query's words best, as (number, score), among those `allowed` (a mask over the n texts)."""
    scores = np.zeros(n, dtype=np.float32)
    for w in set(words(query)):
        if w in posts:
            ids, weight = posts[w]
            scores[ids] += weight
    scores[~allowed] = 0
    return [(int(i), float(scores[i])) for i in np.argsort(-scores)[:k] if scores[i] > 0]


class Collection:
    def __init__(self, acts=ACTS):
        meta = json.loads((Path(acts) / 'laws.json').read_text(encoding='utf-8'))
        self.titles = meta['titles']
        self.versions = {law: [v['signed'] for v in d['versions']] for law, d in meta['laws'].items()}
        self.since = {law: d.get('since', d['versions'][0]['signed']) for law, d in meta['laws'].items()}
        self.rows = [json.loads(l) for l in open(Path(acts) / 'sections.jsonl', encoding='utf-8')]
        for r in self.rows:
            r['signed'] = set(r['signed'])
        self.known = {}
        for r in self.rows:
            self.known.setdefault(r['law'], set()).add(r['section'])
        self.posts = bm25_postings(f"{r['law']} {r['heading']} {r['text']}" for r in self.rows)

    # --- which text applies on a date ---

    def version(self, law, date):
        """Signing date of the version of `law` shown for `date`: the latest signed on or before it. None if the law
        had no document at all by then (it did not exist yet). If it existed but its versions from then carry no
        text, the earliest version with text stands in."""
        if date < self.since[law]:
            return None
        signed = self.versions[law]
        before = [s for s in signed if s <= date]
        return before[-1] if before else signed[0]

    @lru_cache(maxsize=64)
    def _live(self, date):
        at = {law: self.version(law, date) for law in self.versions}
        return np.fromiter((at[r['law']] in r['signed'] for r in self.rows), dtype=bool, count=len(self.rows))

    def law(self, name):
        """The collection's name for a law given as an everyday name, an abbreviation or a formal title; else None."""
        n = name.strip().strip('.,:;"\'')
        for cand in (ABBREVIATIONS.get(n.upper()), n.lower(), self.titles.get(n.lower()), canon_law(n) if ' ' not in n else None):
            if cand in self.versions:
                return cand
        return None

    def _row(self, law, section, date):
        live = self._live(date)
        return next((r for i, r in enumerate(self.rows) if live[i] and r['law'] == law and r['section'] == section), None)

    # --- the three tools; each returns the text shown to the model ---

    def search(self, query, date, k=5):
        """The k sections that match the query's words best, as (row, score), among those in force on `date`."""
        return [(self.rows[i], s) for i, s in bm25_best(self.posts, len(self.rows), query, self._live(date), k)]

    @staticmethod
    def hits_text(hits):
        if not hits:
            return 'Ingen bestemmelser fundet. Prøv andre ord.'
        return '\n'.join(f"{r['law']} § {r['section']}" + (f" [{r['heading']}]" if r['heading'] else '') + ': '
                         + ' '.join(r['text'].split())[:240] + (f" ({r['note']})" if r.get('note') else '') for r, _ in hits)

    def _unknown_law(self, name):
        close = difflib.get_close_matches(name.lower(), list(self.versions), n=5, cutoff=0.5)
        return (f'Ukendt lov: "{name}" findes ikke i samlingen under det navn.'
                + (f' Navne, der ligner: {", ".join(close)}.' if close else '') + ' Brug law_search til at finde lovens navn.')

    def sections_text(self, name, date):
        law = self.law(name)
        if not law:
            return self._unknown_law(name)
        if not self.version(law, date):
            return f'{law} fandtes ikke på afgørelsesdatoen (første udgave er fra {self.since[law]}).'
        live = self._live(date)
        rows = [r for i, r in enumerate(self.rows) if live[i] and r['law'] == law]
        rows.sort(key=lambda r: (int(r['section'].split()[0]), r['section']))
        width = max(20, min(70, 6000 // max(len(rows), 1) - 10))  # a long law gets shorter openings, not a longer list
        lines = [f"§ {r['section']}: " + ' '.join(r['text'].split())[len(r['section']) + 3:][:width].strip() for r in rows]
        return f'{law}, {len(rows)} paragraffer:\n' + '\n'.join(lines)

    def read(self, name, section, date, part=1):
        """One section in full, as (its row, the text shown); the row is None when there is no such section."""
        law = self.law(name)
        if not law:
            return None, self._unknown_law(name)
        try:
            sec = canon_section(re.sub(r'^§\s*', '', str(section).strip()))
        except AttributeError:
            return None, f'Ugyldigt paragrafnummer: "{section}". Skriv fx "16" eller "16 A".'
        row = self._row(law, sec, date)
        if not self.version(law, date):
            return None, f'{law} fandtes ikke på afgørelsesdatoen (første udgave er fra {self.since[law]}).'
        if not row:
            return None, f'{law} har ingen § {sec} på denne dato. Brug list_sections for at se lovens paragraffer.'
        parts = [row['text'][i:i + PART] for i in range(0, len(row['text']), PART)]
        part = min(max(int(part), 1), len(parts))
        more = f'; hent næste del med part={part + 1}' if part < len(parts) else ''
        note = f' (del {part} af {len(parts)}{more})' if len(parts) > 1 else ''
        heading = ''.join(f'[{t}]\n' for t in (row['heading'], row.get('note')) if t)
        return row, f"{law} § {sec}{note}\n{heading}{parts[part - 1]}"

    def read_text(self, *args, **kw):
        return self.read(*args, **kw)[1]
