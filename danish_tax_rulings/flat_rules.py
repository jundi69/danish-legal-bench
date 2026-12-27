"""The provisions a decision lists as its basis, read from a rules block that has lost its line breaks.

`provisions.listed_in_rules` reads a rules block line by line: a provision counts when it stands on a heading line or
opens a quoted section. The questions built from Dynaword's tax subset carry the rules block as one line, so that
reader finds nothing in them. This reader works on running text. It takes a law named together with a § only where
the law's name opens with a capital letter: a heading or the start of a sentence. The references a quoted statute
makes onward ("jf. statsskattelovens §§ 4-6") are written in lower case and are left out, as the line reader leaves
them out. An abbreviation (LL, ABL) is always in capitals, so it counts only at the start or after a sentence end.

Measured 2026-12-26 on the 2,199 Retsinformation questions, whose rules blocks exist with and without line breaks
(line breaks replaced by spaces, compared with `listed_in_rules` on the original): precision 0.969, recall 0.825.
"""
import re

from danish_tax_rulings.provisions import ABBREVIATIONS, BEFORE, _check, _sections, canon_law

# What may stand just before a law's abbreviation for it to open a heading or a sentence.
OPENS = re.compile(r'(?:^|[.:;"“”»«)]\s+|\s[-–]\s)[\'"“”»«]?(?:Uddrag af |Af |I |Efter |Ifølge |Jf\. |Det fremgår af |Det følger af )?$')


def listed_in_flat_rules(rules, known=None):
    out = set()
    for m in BEFORE.finditer(rules):
        name = m.group('name')
        law = canon_law(name)
        if not law or not name[0].isupper():
            continue
        if name in ABBREVIATIONS and not OPENS.search(rules[max(0, m.start() - 40):m.start()]):
            continue
        out |= {(law, _check(law, sec, known)) for sec in _sections(m.group('secs'), len(m.group('sign')) == 2)}
    return out


def listed_flat(item, collection):
    """As `task.listed`, for an item whose rules block is one line: a sorted list of [law, section] the collection holds."""
    pairs = listed_in_flat_rules(item.get('rules', ''), collection.known)
    return sorted([law, sec] for law, sec in pairs if sec in collection.known.get(law, ()))
