from danish_tax_rulings.collection import PART


def test_search_finds_the_section_by_its_words(col):
    hits = col.search('lotteri og væddemål', '2021-06-01')
    assert (hits[0][0]['law'], hits[0][0]['section']) == ('spilleloven', '5')


def test_search_returns_the_wording_in_force_on_the_date(col):
    old = col.search('udlejning fast ejendom', '2017-06-01')[0][0]['text']
    new = col.search('udlejning fast ejendom', '2021-06-01')[0][0]['text']
    assert 'campingpladser' not in old and 'campingpladser' in new
    assert col.search('campingpladser', '2017-06-01') == []


def test_a_law_that_existed_without_text_uses_its_first_text_and_a_law_not_yet_passed_is_not_shown(col):
    assert col.version('momsloven', '2010-01-01') == '2016-01-01'   # existed since 1994; its first text is from 2016
    assert col.version('spilleloven', '2017-06-01') is None        # first document of any kind is from 2018
    assert col.search('lotteri væddemål', '2017-06-01') == []
    assert 'fandtes ikke' in col.read_text('spilleloven', '5', '2017-06-01') and 'fandtes ikke' in col.sections_text('spilleloven', '2017-06-01')


def test_a_note_is_shown_but_not_searched(col):
    assert 'Oprindelig ordlyd fra 2018' in col.hits_text(col.search('lotteri', '2021-06-01')) and '[Oprindelig ordlyd fra 2018]' in col.read_text('spilleloven', '5', '2021-06-01')
    assert col.search('oprindelig ordlyd', '2021-06-01') == []


def test_law_names(col):
    assert col.law('Momslovens') == col.law('ML') == col.law('lov om merværdiafgift') == 'momsloven'
    assert col.law('færdselsloven') is None
    assert 'Ukendt lov' in col.read_text('momslven', '13', '2021-01-01') and 'momsloven' in col.read_text('momslven', '13', '2021-01-01')


def test_read_in_parts_and_missing_section(col):
    first = col.read_text('momsloven', '§ 37', '2021-01-01')
    assert 'del 1 af 2' in first and len(first) < PART + 100
    assert 'del 2 af 2' in col.read_text('momsloven', '37', '2021-01-01', part=2)
    assert 'ingen § 99' in col.read_text('momsloven', '99', '2021-01-01')
    assert 'Ugyldigt' in col.read_text('momsloven', 'stk. 2', '2021-01-01')


def test_list_sections(col):
    out = col.sections_text('momsloven', '2021-01-01')
    assert out.startswith('momsloven, 2 paragraffer') and '§ 13: Følgende varer' in out and '§ 37' in out
