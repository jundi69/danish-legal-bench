import json

import pytest

from danish_tax_rulings.collection import PART, Collection

LAWS = {'laws': {
    'momsloven': {'title': 'lov om merværdiafgift', 'since': '1994-01-01', 'versions': [{'signed': '2016-01-01'}, {'signed': '2020-01-01'}]},
    'spilleloven': {'title': 'lov om spil', 'since': '2018-01-01', 'versions': [{'signed': '2018-01-01'}]},
}, 'titles': {'lov om merværdiafgift': 'momsloven', 'lov om spil': 'spilleloven'}}
SECTIONS = [
    {'law': 'momsloven', 'section': '13', 'heading': 'Fritagelser', 'text': '§ 13. Følgende varer er fritaget for afgift: udlejning af fast ejendom.', 'signed': ['2016-01-01']},
    {'law': 'momsloven', 'section': '13', 'heading': 'Fritagelser', 'text': '§ 13. Følgende varer er fritaget for afgift: udlejning af fast ejendom og campingpladser.', 'signed': ['2020-01-01']},
    {'law': 'momsloven', 'section': '37', 'heading': 'Fradrag', 'text': '§ 37. Virksomheder kan fradrage afgiften. ' + 'x' * (PART + 50), 'signed': ['2016-01-01', '2020-01-01']},
    {'law': 'spilleloven', 'section': '5', 'heading': 'Definitioner', 'note': 'Oprindelig ordlyd fra 2018', 'text': '§ 5. Spil: lotteri, kombinationsspil og væddemål.', 'signed': ['2018-01-01']},
]


@pytest.fixture(scope='session')
def col(tmp_path_factory):
    """A four-section statute collection with two versions of one section."""
    d = tmp_path_factory.mktemp('acts')
    (d / 'laws.json').write_text(json.dumps(LAWS), encoding='utf-8')
    (d / 'sections.jsonl').write_text('\n'.join(json.dumps(r) for r in SECTIONS), encoding='utf-8')
    return Collection(d)
