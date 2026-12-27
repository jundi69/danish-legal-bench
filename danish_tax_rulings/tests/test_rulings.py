"""The earlier rulings: the time rule, the two tools, the track that offers them, and that no other track changed."""
import hashlib
import importlib.util
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from danish_tax_rulings.exchanges import example
from danish_tax_rulings.collection import bm25_best, bm25_postings
from danish_tax_rulings.rulings import HANDED_ON, PART, Rulings, cited_rulings
from danish_tax_rulings.run import attempt
from danish_tax_rulings.task import LAST_CALL, LOOKUP_TRACKS, RULING_TOOLS, RULINGS_ASK, TOOLS, call_ruling_tool, is_failure, messages
from danish_tax_rulings.tests.test_task import ITEM, call, serve

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('build_rulings', ROOT / 'tools' / 'build_rulings.py')
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def doc(eli, signed, number, title, text, year=2021, published=None, body=''):
    return {'document': eli, 'published': published or signed, 'skm': f'SKM{year}.{number}.SR', 'year': year, 'number': number, 'authority': 'SR',
            'decided': build.decided(signed, body, year), 'title': title, 'summary': build.summary(text), 'text': text}


def flat(year, number, authority, text):
    return {'skm': f'SKM{year}.{number}.{authority}', 'year': year, 'number': number, 'authority': authority, 'decided': '', 'title': '',
            'summary': build.summary(text), 'text': text, 'documents': [f'skm/{year}/{number}']}


OWN = 'eli/retsinfo/2021/500'
RULED = {**ITEM, 'source_eli': OWN,  # decided 2021-06-01
         'reasoning': 'Se SKM2020.7.LSR, SKM 2021.3 SR, SKM2021.4.SR, SKM2021.20.SR, SKM2021.30.SR og SKM1999.1.LR.'}


@pytest.fixture(scope='module')
def rul(tmp_path_factory):
    path = tmp_path_factory.mktemp('rulings') / 'rulings.sqlite'
    rets = [
        [doc('eli/a', '2021-05-31', 3, 'Campingplads dagen før', 'Udlejning af campingplads var momsfri. ' + 'x' * PART + 'SLUT')],
        [doc('eli/b', '2021-06-01', 4, 'Campingplads samme dag', 'Udlejning af campingplads.')],
        [doc('eli/c', '2021-08-01', 5, 'Campingplads senere', 'Udlejning af campingplads.')],
        # the question's own ruling, published twice, the second time with a decision date that is too early
        [doc(OWN, '2021-06-01', 20, 'Campingplads egen', 'Udlejning af campingplads.'), doc('eli/d', '2021-01-01', 20, 'Campingplads egen', 'Udlejning af campingplads.')],
    ]
    build.write(path, [('retsinformation', build.merge(d)) for d in rets] + [
        ('dynaword', flat(2020, 7, 'LSR', 'Campingplads og moms i Landsskatteretten.')),
        ('dynaword', flat(2021, 30, 'SR', 'Campingplads fra samme år uden dato.')),
        ('dynaword', flat(2022, 1, 'HR', 'Campingplads fra året efter.'))])
    return Rulings(path)


def seen(rul, date, own=OWN):
    return {r['skm'] for r, _ in rul.search('campingplads', date, own, 40)}


def test_time_rule(rul):
    assert seen(rul, '2021-06-01') == {'SKM2021.3.SR', 'SKM2020.7.LSR'}  # not the same day, not a year alone in the same year, nothing later
    assert seen(rul, '2021-05-31') == {'SKM2020.7.LSR'}
    assert seen(rul, '2020-12-31') == set()  # a year alone counts as the year's last day
    assert seen(rul, '2021-01-01') == {'SKM2020.7.LSR'}
    assert 'SKM2021.30.SR' in seen(rul, '2022-01-01') and 'SKM2022.1.HR' not in seen(rul, '2022-12-31')
    for skm in ('SKM2021.4.SR', 'SKM2021.5.SR', 'SKM2021.20.SR', 'SKM2021.30.SR', 'SKM2022.1.HR'):
        row, text = rul.read(skm, '2021-06-01', OWN)
        assert row is None and is_failure(text) and text == rul.read('SKM2003.9.SR', '2021-06-01', OWN)[1].replace('SKM2003.9.SR', skm)


def test_the_own_ruling_is_hidden_whatever_its_date_says(rul):
    row = next(r for r in rul.rows if r['skm'] == 'SKM2021.20.SR')
    assert row['latest'] == '2021-06-01'  # of two dates the later one
    for own in (OWN, 'eli/d'):
        assert 'SKM2021.20.SR' not in seen(rul, '2023-01-01', own) and rul.read('2021.20', '2023-01-01', own)[0] is None
    assert 'SKM2021.20.SR' in seen(rul, '2023-01-01', 'eli/another')
    assert 'SKM2020.7.LSR' not in seen(rul, '2023-01-01', 'skm/2020/7')  # a question made from a Dynaword document


def test_the_builder_reads_an_uncertain_date_as_the_later_one():
    header = 'Skatterådsmøde den 19. november 2024 - SKM2024.599.SR'
    assert build.decided('2024-03-19', header, 2024) == '2024-11-19' and build.decided('', header, 2024) == '2024-11-19'
    assert build.decided('2023-05-23', 'Skatterådsmøde 23. maj 2024 - SKM2023.269.SR', 2023) == '2023-05-23'  # after the SKM year: a slip
    assert build.decided('', 'ingen dato', 2024) == ''
    assert build.own_number(header) == (2024, 599)
    assert build.merge([doc('eli/x', '2021-02-02', 9, 't', 'a'), {**doc('eli/y', '2021-03-03', 9, 't', 'b'), 'decided': ''}])['decided'] == ''


def test_a_second_publication_without_a_number_is_tied_to_its_ruling():
    text = ' '.join(f'Sætning nummer {i} om tændblokke.' for i in range(60))
    record = build.merge([doc('eli/x', '2020-12-16', 18, 't', text)])
    other = build.merge([doc('eli/z', '2020-12-16', 19, 't', ' '.join(f'Helt andre forhold, punkt {i}.' for i in range(60)))])
    again = {'eli': 'eli/y', 'signed': '2021-10-15', 'body': text, 'text': text.replace('. ', '.\n')}
    assert build.add_republished([other, record], [again]) == [('eli/y', 'SKM2021.18.SR')]
    assert record['documents'] == ['eli/x', 'eli/y'] and record['decided'] == '2021-10-15' and other['documents'] == ['eli/z']
    assert not build.same_text(build.letters(text), build.letters(text + ' Nye forhold.' * 100))  # a longer follow-up with the same facts is another ruling


@pytest.fixture(scope='module')
def web(tmp_path_factory):
    """Rulings that name provisions and cite each other."""
    path = tmp_path_factory.mktemp('web') / 'rulings_v2.sqlite'
    build.write(path, [('dynaword', flat(2010, 1, 'LSR', 'Hovedsagen om helt andre ord.')),
                       ('dynaword', flat(2012, 2, 'SR', 'Kapitalejer og bil. ' + 'y ' * build.SUMMARY + 'Skildpadde. Se SKM2010.1.LSR og SKM2012.2.SR.')),
                       ('dynaword', flat(2013, 3, 'SR', 'Afgørelsen bygger på ligningslovens § 16, stk. 4, om fri bil.')),
                       ('dynaword', flat(2013, 4, 'SR', 'Afgørelsen bygger på ligningslovens § 7, om 16 fri biler, bil, bil.')),
                       ('dynaword', flat(2020, 5, 'SR', 'Skildpadde skildpadde. Se SKM2013.4.SR.'))])
    return Rulings(path)


def test_the_search_reads_the_whole_text_and_follows_citations(web):
    hits = web.search('skildpadde', '2015-01-01', OWN)
    assert [r['skm'] for r, _ in hits] == ['SKM2012.2.SR', 'SKM2010.1.LSR']  # the word stands past the summary; the cited ruling lacks it
    assert hits[1][1] == pytest.approx(HANDED_ON * hits[0][1])  # and nothing for citing itself
    assert 'SKM2010.1.LSR' not in [r['skm'] for r, _ in web.search('skildpadde', '2015-01-01', 'skm/2010/1')]  # the own ruling stays hidden though cited


def test_a_hidden_ruling_hands_nothing_on(web):
    assert 'SKM2013.4.SR' not in [r['skm'] for r, _ in web.search('skildpadde', '2015-01-01', OWN)]  # cited only by a ruling of 2020
    assert 'SKM2013.4.SR' in [r['skm'] for r, _ in web.search('skildpadde', '2021-01-01', OWN)]


def test_a_named_provision_finds_the_rulings_that_name_it(web):
    score = lambda query: {r['skm']: s for r, s in web.search(query, '2015-01-01', OWN)}  # noqa: E731
    for query in ('LL § 16', '§ 16 i ligningsloven', 'ligningslovens § 16, stk. 4'):
        assert max(score(query), key=score(query).get) == 'SKM2013.3.SR', query


def test_version_1_files_are_searched_as_before(web, tmp_path):
    old = tmp_path / 'rulings.sqlite'
    shutil.copy(web.path, old)
    with closing(sqlite3.connect(old)) as db:
        db.executescript('DROP TABLE postings; DROP TABLE meta; ALTER TABLE rulings DROP COLUMN cites; PRAGMA user_version = 0;')
    one = Rulings(old)
    assert (one.version, web.version) == (1, 2) and one.search('skildpadde', '2015-01-01', OWN) == []
    posts = bm25_postings(f"{r['title']} {r['summary']}" for r in one.rows)
    assert [(r['skm'], s) for r, s in one.search('fri bil', '2015-01-01', OWN)] == [
        (one.rows[i]['skm'], s) for i, s in bm25_best(posts, len(one.rows), 'fri bil', one.latest < '2015-01-01', 5)]


def test_a_file_built_with_another_stemmer_is_refused(web, tmp_path):
    other = tmp_path / 'rulings_v2.sqlite'
    shutil.copy(web.path, other)
    with closing(sqlite3.connect(other)) as db:
        db.execute("UPDATE meta SET stemmer = '0.0'")
        db.commit()
    with pytest.raises(SystemExit, match='snowballstemmer 0.0'):
        Rulings(other)


def test_reading_in_parts(rul):
    row, one = rul.read('SKM2021.3.SR', '2021-06-01', OWN)
    assert row['skm'] == 'SKM2021.3.SR' and one.startswith('SKM2021.3.SR, 2021-05-31, Skatterådet (del 1 af 2; hent næste del med part=2)\n[Campingplads dagen før]\n')
    two = rul.read('skm: SKM 2021.3', '2021-06-01', OWN, 2)[1]
    assert '(del 2 af 2)' in two and two.endswith('SLUT') and 'SLUT' not in one
    assert rul.read('2021.3', '2021-06-01', OWN, 9)[1] == two  # a part past the end is the last part
    assert '(del 1 af 1)' in rul.read('SKM2020.7.LSR', '2021-06-01', OWN)[1]


def test_calls_are_checked_like_the_statute_tools(rul):
    run = lambda name, args: call_ruling_tool(rul, RULED, name, args, [], [])  # noqa: E731
    for name, args in (('ruling_read', {}), ('ruling_read', {'skm': 'den nyeste'}), ('ruling_read', {'skm': 'SKM2021.3.SR', 'part': 'x'}),
                       ('ruling_search', {}), ('ruling_delete', {})):
        assert is_failure(run(name, args)), (name, args)
    assert run('ruling_search', {'query': 'kvantefysik'}) == 'Ingen afgørelser fundet. Prøv andre ord.'
    assert 'ruling_read' in run('ruling_delete', {}) and 'law_search' in run('ruling_delete', {})


def test_cited_rulings():
    assert cited_rulings('SKM2021.326.SR, SKM 2019.5 LSR og SKM2008.1002') == {(2021, 326), (2019, 5), (2008, 1002)} and cited_rulings(None) == set()


def test_the_track_is_lookup_must_with_the_new_sentences_and_tools(col, rul):
    must, new = messages(RULED, 'lookup_must'), messages(RULED, 'lookup_rulings')
    assert new[0] == must[0] and new[1]['content'].replace(RULINGS_ASK, '') == must[1]['content'] and new[1]['content'].count(RULINGS_ASK) == 1
    assert 'SKM2020.7' not in new[1]['content']  # the council's reasoning stays out of the prompt
    script = [
        {'role': 'assistant', 'content': '', 'tool_calls': [call('ruling_search', query='campingplads'), call('law_read_section', law='momsloven', section='13')]},
        {'role': 'assistant', 'content': '', 'tool_calls': [call('ruling_read', skm='SKM2020.7.LSR'), call('ruling_read', skm='SKM2021.20.SR')]},
        {'role': 'assistant', 'content': '', 'tool_calls': [call('ruling_read', skm='SKM2020.7.LSR')]},
        {'role': 'assistant', 'content': 'Se SKM2020.7.LSR og momslovens § 13.\nSvar: Ja'}]
    server, sent = serve(script)
    try:
        row = attempt(RULED, 'lookup_rulings', col, f'http://127.0.0.1:{server.server_port}/v1', 'scripted', {}, rulings=rul)
    finally:
        server.shutdown()
    assert all(r['tools'] == TOOLS + RULING_TOOLS for r in sent)
    assert row['rulings_version'] == 2
    assert row['r_listed'] == ['SKM2020.7.LSR', 'SKM2021.3.SR']  # cited, held, and old enough; the own ruling is not among them
    assert sorted(set(row['r_shown'])) == ['SKM2020.7.LSR', 'SKM2021.3.SR'] and row['r_opened'] == ['SKM2020.7.LSR'] * 2 and row['r_listed_opened'] is True
    assert [c['failed'] for c in row['calls']] == [False, False, False, True, False] and [c['repeat'] for c in row['calls']] == [False] * 4 + [True]
    assert row['opened'] == [['momsloven', '13']] and row['reward'] == 1.0
    assert example(row, RULED)['tools'] == TOOLS + RULING_TOOLS  # a training example made from it shows the tools it had


def test_the_upper_bound_track_shows_the_cited_rulings_first_and_is_never_trained_on(col, rul, tmp_path, monkeypatch):
    assert messages(RULED, 'lookup_rulings_top') == messages(RULED, 'lookup_rulings')  # the same prompt: only the search differs
    shown = []
    text = call_ruling_tool(rul, RULED, 'ruling_search', {'query': 'campingplads'}, shown, [], first={'SKM2020.7.LSR', 'SKM2021.3.SR'})
    assert shown[:2] == ['SKM2020.7.LSR', 'SKM2021.3.SR'] and text.startswith('SKM2020.7.LSR') and len(shown) == len(set(shown))
    server, _ = serve([{'role': 'assistant', 'content': '', 'tool_calls': [call('ruling_search', query='noget helt andet'), call('law_read_section', law='momsloven', section='13')]},
                       {'role': 'assistant', 'content': 'Svar: Ja'}])
    try:  # through the run loop: an unrelated search still shows the cited rulings first; the plain ruling track does not
        top = attempt(RULED, 'lookup_rulings_top', col, f'http://127.0.0.1:{server.server_port}/v1', 'scripted', {}, rulings=rul)
    finally:
        server.shutdown()
    assert top['track'] == 'lookup_rulings_top' and top['r_shown'][:2] == top['r_listed'] == ['SKM2020.7.LSR', 'SKM2021.3.SR']
    files = {n: tmp_path / n for n in ('items.jsonl', 'rows.jsonl', 'out.jsonl')}
    files['items.jsonl'].write_text(json.dumps(RULED), encoding='utf-8')
    files['rows.jsonl'].write_text(json.dumps({'id': RULED['id'], 'track': 'lookup_rulings_top', 'lookup_version': 3}), encoding='utf-8')
    from danish_tax_rulings import exchanges
    monkeypatch.setattr('sys.argv', ['exchanges', str(files['items.jsonl']), str(files['out.jsonl']), str(files['rows.jsonl'])])
    with pytest.raises(SystemExit, match='upper-bound'):
        exchanges.main()
    assert not files['out.jsonl'].exists()


def test_other_tracks_do_not_get_the_ruling_tools(col):
    server, sent = serve([{'role': 'assistant', 'content': '', 'tool_calls': [call('ruling_search', query='moms')]}, {'role': 'assistant', 'content': 'Svar: Ja'}])
    try:
        row = attempt(ITEM, 'lookup_must', col, f'http://127.0.0.1:{server.server_port}/v1', 'scripted', {})
    finally:
        server.shutdown()
    assert sent[0]['tools'] == TOOLS and not [k for k in row if k.startswith('r_')]
    assert sent[1]['messages'][-1]['content'] == 'Ukendt værktøj: ruling_search. Brug law_search, law_list_sections eller law_read_section.'


def test_existing_tracks_are_unchanged(col):
    """Hashes taken from the code as it was before the ruling tools (2026-12-25); look-up prompts as of loop version 3."""
    h = lambda o: hashlib.sha256(json.dumps(o, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]  # noqa: E731
    assert (h(TOOLS), h(LAST_CALL)) == ('3c4eb09073179d0e', 'c3ce65bfcbea03ba')
    assert {t: h(messages(ITEM, t, col)) for t in ('rules', 'closed', 'paste', 'lookup', 'lookup_must')} == {
        'rules': '4c659456308900f1', 'closed': 'ecb1158e07632365', 'paste': '7c01f0c30c102f3b', 'lookup': 'ee2a6db1be43472e', 'lookup_must': '209ea3e4f8e94b6c'}  # the two look-up hashes are those of loop version 3 (10 rounds)
    assert LOOKUP_TRACKS[:2] == ('lookup', 'lookup_must')
