"""Turn the fetched statutes (data/acts/xml/, see tools/fetch_acts.mjs) into the look-up collection.

Writes two files into data/acts/:

- laws.json: every law with its versions in date order, and `titles`, which maps a formal title ("lov om afgift af
  elektricitet") to the law's everyday name ("elafgiftsloven").
- sections.jsonl: one row per distinct section text: law, section number, the heading it stands under, the text, and
  the versions (by signing date) that hold exactly this text. A section that reads the same in six consolidations is
  one row, so a search sees each wording once.

A law is named by its everyday name in lower case where Retsinformation gives one, else by its formal title.
Acts from before about 2007 come without their text in that feed. For the ones listed in tools/fetch_acts.mjs the
text is taken from the Retsinformation part of Danish Dynaword (same document id; the dataset card gives its licence
as "Danish Copyright Law"); today that is statsskatteloven of 1922, in its wording as passed, with later repeals not
applied. Such sections carry a note saying so, which the tools show and the search does not index.

Which version applies on a date: the latest act or consolidation signed on or before that date. A law with no
document at all signed by then did not exist yet and is not shown; a law that existed, but whose versions from then
come without text, is shown in its earliest version that has text. Amending acts passed
after that consolidation are not applied, so a section changed between two consolidations shows its older wording
until the next consolidation; danish_tax_rulings/check_corpus.py measures how often the wording differs from what decisions quote.

    python -m danish_tax_rulings.build_corpus
"""
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from danish_tax_rulings.provisions import canon_law, canon_section

ACTS = Path(__file__).resolve().parent.parent / 'data' / 'acts'
BREAK = {'Stk', 'Indentatio', 'Tr', 'Paragraf'}


def clean_title(t):
    """'Bekendtgørelse af lov om spil (* 1)' -> 'lov om spil'."""
    t = re.sub(r'\(\*\s*\d+\)', '', t or '').strip()
    return re.sub(r'^bekendtgørelse af ', '', t.lower()).strip()


def law_name(popular, title):
    """Everyday name if there is one ("Spilleloven", or "(ligningsloven)" closing the title), else the title."""
    p = re.sub(r'\(\*\s*\d+\)', '', popular or '').strip().lower()
    if not p:
        m = re.search(r'\(([a-zæøå-]+loven)\)\s*$', clean_title(title))
        p = m.group(1) if m else ''
    if p and ' ' not in p:
        return canon_law(p) or p
    return p or clean_title(title)


def text_of(el, out):
    if el.tag in BREAK:
        out.append('')
    if el.tag == 'Td' and out[-1]:
        out[-1] += ' |'
    if el.tag in ('Explicatus', 'Char'):
        t = ' '.join(''.join(el.itertext()).split())
        if t:
            out[-1] += (' ' if out[-1] else '') + t
        return
    for child in el:
        text_of(child, out)


def heading_of(el):
    r = el.find('Rubrica')
    return ' '.join(''.join(r.itertext()).split()) if r is not None else ''


def sections_of(root):
    """[(section, heading, text)] for the document's own sections, first occurrence of each number."""
    heading = {}
    for tag in ('Kapitel', 'ParagrafGruppe'):  # the nearer heading wins
        for group in root.iter(tag):
            h = heading_of(group)
            if h:
                for p in group.iter('Paragraf'):
                    heading[p] = h
    out, seen = [], set()
    for p in root.iter('Paragraf'):
        ex = p.find('Explicatus')
        m = re.match(r'§\s*(\d+\s?[A-Za-zÆØæø]?)\s*\.?$', ''.join(ex.itertext()).strip()) if ex is not None else None
        if not m:
            continue
        sec = canon_section(m.group(1))
        if sec in seen:
            continue
        seen.add(sec)
        lines = ['']
        text_of(p, lines)
        out.append((sec, heading.get(p, ''), '\n'.join(l for l in lines if l)))
    return out


def sections_of_markdown(text, year):
    """The same, for a Dynaword document: sections open with a bold line, "**§ 4 **". `year` is unused here."""
    parts = re.split(r'^\*\*§\s*(\d+\s?[A-Za-z]?)\s*\.?\s*\*\*\s*$', text, flags=re.M)
    out = []
    for number, body in zip(parts[1::2], parts[2::2]):
        body = re.sub(r'\*\*|(?<!\w)\*(?!\s)|(?<!\s)\*(?!\w)', '', body)
        lines = [' '.join(l.split()) for l in re.split(r'\n\s*\n', body) if l.strip()]
        out.append((canon_section(number), '', f'§ {canon_section(number)}.\n' + '\n'.join(lines)))
    return out


def main():
    listed = {r['eli']: r for r in map(json.loads, (ACTS / 'list.jsonl').read_text(encoding='utf-8').splitlines())}
    docs = []
    for f in sorted((ACTS / 'xml').glob('*.xml')):
        root = ET.parse(f).getroot()
        meta = root.find('Meta')
        get = lambda tag: (meta.findtext(tag) or '').strip()
        eli = 'eli/' + f.stem.replace('_', '/')
        sections, note = sections_of(root), ''
        extra = ACTS / 'dynaword' / f"{get('DocumentId')}.json"
        if not sections and extra.exists():
            sections = sections_of_markdown(json.loads(extra.read_text(encoding='utf-8'))['text'], get('DiesSigni')[:4])
            note = f"Oprindelig ordlyd fra {get('DiesSigni')[:4]}; senere ændringer og ophævelser er ikke indarbejdet."
        docs.append({'eli': eli, 'short': listed[eli]['short'], 'title': get('DocumentTitle'), 'note': note,
                     'popular': get('PopularTitle'), 'signed': get('DiesSigni'), 'sections': sections})

    # All versions with one formal title carry the everyday name of the newest version that has one: a consolidation
    # without a name takes it, and so does one whose name is older ("pesticidafgiftsloven") or misspelt.
    by_title = {}
    for d in sorted(docs, key=lambda d: d['signed']):
        d['law'] = law_name(d['popular'], d['title'])
        if d['law'] != clean_title(d['title']):
            by_title[clean_title(d['title'])] = d['law']
    for d in docs:
        d['law'] = by_title.get(clean_title(d['title']), d['law'])

    since = {}  # the earliest document of each law, with or without text: the law did not exist before it
    for d in docs:
        since[d['law']] = min(since.get(d['law'], d['signed']), d['signed'])
    laws, rows = {}, {}
    for d in sorted(docs, key=lambda d: d['signed']):
        if not d['sections']:
            continue
        law = laws.setdefault(d['law'], {'title': clean_title(d['title']), 'since': since[d['law']], 'versions': []})
        law['title'] = clean_title(d['title'])
        law['versions'].append({'eli': d['eli'], 'short': d['short'], 'signed': d['signed'], 'sections': len(d['sections'])})
        for sec, heading, text in d['sections']:
            key = (d['law'], sec, hashlib.sha1(text.encode()).hexdigest())
            rows.setdefault(key, {'law': d['law'], 'section': sec, 'heading': heading, 'note': d['note'], 'text': text, 'signed': []})['signed'].append(d['signed'])

    titles = {t: n for t, n in by_title.items()}
    titles.update({v['title']: k for k, v in laws.items() if v['title'] != k})
    (ACTS / 'laws.json').write_text(json.dumps({'laws': laws, 'titles': titles}, ensure_ascii=False, indent=1), encoding='utf-8')
    with open(ACTS / 'sections.jsonl', 'w', encoding='utf-8') as f:
        for r in rows.values():
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    empty = sum(not d['sections'] for d in docs)
    print(f'{len(docs)} documents ({empty} without sections), {len(laws)} laws, '
          f'{sum(len(d["sections"]) for d in docs)} sections in all versions, {len(rows)} distinct section texts')


if __name__ == '__main__':
    main()
