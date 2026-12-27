"""The earlier rulings behind the ruling tools: keyword search and reading, limited to rulings older than the question.

Built by tools/build_rulings.py from the Skatterådet rulings on Retsinformation and Danish Dynaword's tax subset, one
record per SKM number. The file is not in git.

The time rule, applied in every call. A record carries `latest`, the last day the ruling can have been decided: the
decision date where a source gives one, else the last day of the SKM year (a ruling is published after it is decided,
so its SKM year is never earlier than its decision). It is visible for a question decided on date D only if `latest`
is before D. For a record with a year alone that means the year is before D's year.

The question's own ruling is never visible: neither a record made from the question's own document, nor one with that
document's SKM number. A ruling that is hidden is answered as one that is not there, so the reply gives nothing away.

Search, version 2 (2026-12-25): a ruling's score for a query is the sum of three parts, then a boost.
- the statute search's BM25 with the same stemming over title and summary (this alone is version 1);
- the same BM25 over title and whole text;
- for each provision the query names ("ligningsloven § 16"), the rarity (idf) of that provision among the rulings, if
  the ruling names it too;
- each of the 20 best visible rulings then hands a quarter of its score to every ruling it cites, since the council's
  practice is found by following citations. Hidden rulings hand on nothing.
The weights are worked out by tools/build_rulings.py and stored in the file; a search reads only its own words' rows.
Full texts stay on disk, compressed, and are read one at a time.

VERSION picks the file and with it the search. Set it to 1 to repeat the runs from before version 2.
"""
import json
import re
import sqlite3
import zlib
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import numpy as np

from danish_tax_rulings.collection import bm25_best, bm25_postings, words
from danish_tax_rulings.provisions import cited

VERSION = 2
FILES = {1: 'rulings.sqlite', 2: 'rulings_v2.sqlite'}
FILE = Path(__file__).resolve().parent.parent / '.pod' / 'rulings' / FILES[VERSION]
TOP, HANDED_ON = 20, 0.25  # how many of the best rulings pass score on to those they cite, and what share
PART = 6000  # characters of a ruling shown per call
SUFFIXES = 'SR|LSR|BR|ØLR|VLR|HR|SHR|LR|SKAT|SKTST|SKST|TSS|DEP|SANST|VURDST|SPN|EFD|MOTORST|TOLDST|GÆLDST|ToldSkat|ET|EU|DOM|KM|SØLR|ST'
# "SKM2021.326.SR" and the ways it is mistyped: "SKM 2021.326 SR", "SKM2021, 326.SR", "SKM.2021.326".
SKM = re.compile(r'SKM[\s:.-]*(\d{4})\s*[.,:\-]?\s*(\d{1,4})(?!\d)(?:\s*[.,:\-]?\s*(' + SUFFIXES + r')(?![A-Za-zÆØÅæøå]))?')
AUTHORITIES = {'SR': 'Skatterådet', 'LR': 'Ligningsrådet', 'LSR': 'Landsskatteretten', 'HR': 'Højesteret', 'ØLR': 'Østre Landsret',
               'VLR': 'Vestre Landsret', 'BR': 'byretten', 'SHR': 'Sø- og Handelsretten', 'SKAT': 'SKAT', 'SKTST': 'Skattestyrelsen',
               'TSS': 'Told- og Skattestyrelsen', 'DEP': 'Skatteministeriets departement', 'SANST': 'Skatteankestyrelsen',
               'VURDST': 'Vurderingsstyrelsen', 'MOTORST': 'Motorstyrelsen', 'TOLDST': 'Toldstyrelsen', 'GÆLDST': 'Gældsstyrelsen'}


def cited_rulings(text):
    """Every (year, number) the text cites as an SKM number."""
    return {(int(m[1]), int(m[2])) for m in SKM.finditer(text or '')}


def provision_words(text):
    """The provisions a text names, as search words. The sign keeps them apart from the words of `collection.words`."""
    return {f'§{law} {section}' for law, section in cited(text)}


class Rulings:
    def __init__(self, path=FILE):
        self.path = Path(path).resolve()
        if not self.path.exists():
            raise SystemExit(f'{self.path} is missing: build it with tools/build_rulings.py')
        with closing(self._open()) as db:
            self.version = db.execute('PRAGMA user_version').fetchone()[0] or 1  # version 1 files carry no number
            names = ('skm', 'year', 'number', 'authority', 'decided', 'latest', 'title', 'summary', 'documents')
            self.rows = [dict(zip(names, r)) for r in db.execute(f'SELECT {", ".join(names)} FROM rulings ORDER BY skm')]
            if self.version == 2:
                built, here = db.execute('SELECT stemmer FROM meta').fetchone()[0], version('snowballstemmer')
                if built != here:  # other stems would silently miss the stored words
                    raise SystemExit(f'{self.path} was built with snowballstemmer {built}, this machine has {here}: install {built}')
                place = {r['skm']: i for i, r in enumerate(self.rows)}
                self.cites = [[place[s] for s in json.loads(c)] for c, in db.execute('SELECT cites FROM rulings ORDER BY skm')]
        self.latest = np.array([r['latest'] for r in self.rows])
        self.by_number, self.by_document = {}, {}
        for i, r in enumerate(self.rows):
            self.by_number.setdefault((r['year'], r['number']), []).append(i)
            for d in json.loads(r['documents']):
                self.by_document.setdefault(d, []).append(i)
        if self.version == 1:
            self.posts = bm25_postings(f"{r['title']} {r['summary']}" for r in self.rows)

    def _open(self):  # one connection per read: a connection must not be shared between threads
        return sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True)

    def visible(self, date, own):
        """Mask over the records: which ones a question decided on `date`, made from document `own`, may see."""
        mask = self.latest < date
        for i in self.by_document.get(own, ()):
            mask[self.by_number[self.rows[i]['year'], self.rows[i]['number']]] = False
        return mask

    def search(self, query, date, own, k=5):
        """The k visible rulings that match the query's words best, as (row, score)."""
        allowed = self.visible(date, own)
        if self.version == 1:
            return [(self.rows[i], s) for i, s in bm25_best(self.posts, len(self.rows), query, allowed, k)]
        scores = np.zeros(len(self.rows), dtype=np.float32)
        with closing(self._open()) as db:
            for w in sorted(set(words(query)) | provision_words(query)):
                for ids, weights in db.execute('SELECT ids, weights FROM postings WHERE word = ?', (w,)):
                    scores[np.frombuffer(ids, np.int32)] += np.frombuffer(weights, np.float32)
        scores[~allowed] = 0
        total = scores.copy()
        for i in np.argsort(-scores, kind='stable')[:TOP]:
            total[self.cites[i]] += HANDED_ON * scores[i]
        total[~allowed] = 0
        return [(self.rows[i], float(total[i])) for i in np.argsort(-total, kind='stable')[:k] if total[i] > 0]

    @staticmethod
    def head(r):
        return f"{r['skm']}, {r['decided'] or r['year']}, {AUTHORITIES.get(r['authority'], r['authority'])}"

    @classmethod
    def hits_text(cls, hits):
        if not hits:
            return 'Ingen afgørelser fundet. Prøv andre ord.'
        return '\n'.join(f"{cls.head(r)}: " + (f"{r['title']}. " if r['title'] else '') + ' '.join(r['summary'].split())[:300] for r, _ in hits)

    def read(self, skm, date, own, part=1):
        """(record, text for the model); the record is None when nothing was opened."""
        m = SKM.search(skm) or re.search(r'(\d{4})\s*[.:]\s*(\d{1,4})(?!\d)()', skm)
        if not m:
            return None, f'Ugyldigt SKM-nummer: "{skm}". Skriv det, som ruling_search viser det.'
        mask = self.visible(date, own)
        found = [self.rows[i] for i in self.by_number.get((int(m[1]), int(m[2])), ()) if mask[i]]
        if not found:
            return None, f'Ukendt afgørelse: "{skm}" findes ikke blandt afgørelserne fra før afgørelsesdatoen. Brug ruling_search til at finde afgørelser.'
        row = next((r for r in found if r['authority'] == m[3]), found[0])
        with closing(self._open()) as db:
            text = zlib.decompress(db.execute('SELECT text FROM rulings WHERE skm = ?', (row['skm'],)).fetchone()[0]).decode('utf-8')
        parts = [text[i:i + PART] for i in range(0, len(text), PART)] or ['']
        part = min(max(int(part), 1), len(parts))
        more = f'; hent næste del med part={part + 1}' if part < len(parts) else ''
        title = f"[{row['title']}]\n" if row['title'] else ''
        return row, f"{self.head(row)} (del {part} af {len(parts)}{more})\n{title}{parts[part - 1]}"

    def listed(self, item):
        """The rulings the council's reasoning cites that the collection holds and the question may see, as SKM numbers."""
        mask = self.visible(item['case_decided'], item['source_eli'])
        return sorted(self.rows[i]['skm'] for key in cited_rulings(item.get('reasoning')) for i in self.by_number.get(key, ()) if mask[i])
