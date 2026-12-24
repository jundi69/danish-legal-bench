"""Checks of the statute collection against the benchmark's questions. No model is involved.

1. Coverage: how many of the provisions the agency lists does the collection hold?
2. Wording: a rules block quotes sections ("§ 13. Følgende varer ..."). Does the collection's text for that section,
   in the version picked for the decision date, begin the same way? And does any version?
3. Keyword search as the baseline a model has to beat: with the facts and the question as the query, how many of the
   listed provisions come back in the top 5, 20, 40 and 50? (40 is what a model can see in 8 searches of 5 hits.)
   Counted apart: provisions the facts or the question already name, which need no search to find.
4. Shared wording: stretches of an item's facts or question that also occur in a section text. The collection is built
   from statutes alone, so it cannot hold a decision; a shared stretch is a question quoting the law (all seven hits in
   the training file were read and are that).

    python -m danish_tax_rulings.check_corpus items/auto_skat_v6_sft_train.jsonl items/auto_skat_v4_sft_val.jsonl

Prints totals per file and writes them to checks/lookup_corpus_check.json. Totals only: no row is printed.
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from danish_tax_rulings.collection import Collection
from danish_tax_rulings.provisions import QUOTED_SECTION, canon_section, cited, listed_in_rules
from danish_tax_rulings.task import listed

ROOT = Path(__file__).resolve().parent.parent


def squash(s):
    return re.sub(r'[^a-zæøå0-9]', '', s.lower())


def quoted_openings(rules, col):
    """(law, section, the first 60 letters after the number) for each quoted section opening under a law heading."""
    out = []
    for law, sec in listed_in_rules(rules, col.known, col.titles):
        for line in rules.split('\n'):
            m = QUOTED_SECTION.match(line.strip())
            if m and canon_section(m.group(1)) == sec:
                rest = squash(line.strip()[m.end():])
                if len(rest) >= 40:
                    out.append((law, sec, rest[:60]))
                    break
    return out


def check(path, col, big):
    rows = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    rnd = random.Random(0)
    n = Counter()
    outside = Counter()
    hits = {5: 0, 20: 0, 40: 0, 50: 0}
    any_hit = {5: 0, 20: 0, 40: 0, 50: 0}
    unnamed_hits = {5: 0, 40: 0}
    for r in rows:
        every = listed_in_rules(r['rules'], col.known, col.titles)
        held = {tuple(p) for p in listed(r, col)}
        n['rows'] += 1
        n['listed'] += len(every)
        n['held'] += len(held)
        n['rows_with_list'] += bool(every)
        n['rows_with_held'] += bool(held)
        outside.update(law for law, sec in every - held)
        for law, sec, opening in quoted_openings(r['rules'], col):
            if law not in col.versions:
                continue
            n['quotes'] += 1
            row = col._row(law, sec, r['case_decided'])
            n['quote_matches_version'] += bool(row and opening in squash(row['text'])[:400])
            n['quote_matches_any'] += any(opening in squash(x['text'])[:400] for x in col.rows if x['law'] == law and x['section'] == sec)
        if held:
            named = cited(r['context'] + ' ' + r['question'], col.known)
            n['held_named_in_question'] += len(held & named)
            n['rows_naming_a_held_provision'] += bool(held & named)
            ranked = [(x['law'], x['section']) for x, _ in col.search(r['context'] + ' ' + r['question'], r['case_decided'], 50)]
            for k in hits:
                got = held & set(ranked[:k])
                hits[k] += len(got)
                any_hit[k] += bool(got)
            for k in unnamed_hits:
                unnamed_hits[k] += len((held - named) & set(ranked[:k]))
        for text in (r['context'], r['question']):
            for _ in range(3):
                if len(text) > 80:
                    i = rnd.randrange(len(text) - 60)
                    n['leak_probes'] += 1
                    n['leak_hits'] += text[i:i + 60] in big
    return {
        'file': Path(path).name, 'questions': n['rows'], 'with_a_list': n['rows_with_list'], 'with_a_held_provision': n['rows_with_held'],
        'listed_provisions': n['listed'], 'held_by_collection': n['held'],
        'laws_outside_most_listed': outside.most_common(8),
        'quoted_openings': n['quotes'], 'matching_picked_version': n['quote_matches_version'], 'matching_any_version': n['quote_matches_any'],
        'held_named_in_question': n['held_named_in_question'], 'questions_naming_a_held_provision': n['rows_naming_a_held_provision'],
        'keyword_search_recall_of_unnamed': {f'top{k}': round(unnamed_hits[k] / max(n['held'] - n['held_named_in_question'], 1), 3) for k in unnamed_hits},
        'keyword_search_recall': {f'top{k}': round(hits[k] / max(n['held'], 1), 3) for k in hits},
        'keyword_search_any_hit': {f'top{k}': round(any_hit[k] / max(n['rows_with_held'], 1), 3) for k in any_hit},
        'wording_probes': n['leak_probes'], 'wording_also_in_a_law': n['leak_hits'],
    }


def main():
    col = Collection()
    big = '\n'.join(r['text'] for r in col.rows)
    out = [check(p, col, big) for p in sys.argv[1:]]
    summary = {'laws': len(col.versions), 'distinct_section_texts': len(col.rows), 'files': out}
    (ROOT / 'checks' / 'lookup_corpus_check.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
