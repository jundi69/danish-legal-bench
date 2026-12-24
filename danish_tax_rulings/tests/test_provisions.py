from danish_tax_rulings.provisions import cited, listed_in_rules

KNOWN = {'ligningsloven': {'5', '5 I', '7', '8 A', '8 B', '16', '16 A'}, 'momsloven': {'3', '4', '13'}}


def test_law_before_section():
    assert cited('jf. ligningslovens § 16 A, stk. 1') == {('ligningsloven', '16 A')}
    assert cited('Selskabsskatteloven § 2, stk. 1, litra c') == {('selskabsskatteloven', '2')}
    assert cited('Momsloven (lovbekendtgørelse nr. 1021 af 26. september 2019) § 13') == {('momsloven', '13')}


def test_several_sections():
    assert cited('statsskattelovens §§ 4-6') == {('statsskatteloven', s) for s in '456'}
    assert cited('aktieavancebeskatningslovens §§ 4 A og 4 B, i et') == {('aktieavancebeskatningsloven', '4 A'), ('aktieavancebeskatningsloven', '4 B')}
    assert cited('ligningslovens § 8 A og § 8 B') == {('ligningsloven', '8 A'), ('ligningsloven', '8 B')}


def test_subsection_numbers_are_not_sections():
    assert cited('Aktieavancebeskatningslovens § 1, stk. 1 og 2') == {('aktieavancebeskatningsloven', '1')}
    assert cited('skatteforvaltningslovens § 26, stk. 1, 2. pkt.') == {('skatteforvaltningsloven', '26')}
    assert cited('selskabsskattelovens § 1, stk. 1, nr. 2 b.') == {('selskabsskatteloven', '1')}


def test_law_after_section():
    assert cited('opgøres efter §§ 3-5 i pensionsafkastbeskatningsloven') == {('pensionsafkastbeskatningsloven', s) for s in '345'}
    assert cited('jf. § 2, stk. 1, i kildeskatteloven') == {('kildeskatteloven', '2')}


def test_abbreviation_alias_and_generic():
    assert cited('LL § 7 og SEL § 13') == {('ligningsloven', '7'), ('selskabsskatteloven', '13')}
    assert cited('merværdiafgiftslovens § 13') == {('momsloven', '13')}
    assert cited('efter lovens § 3 og denne lov § 4') == set()


def test_letter_checked_against_the_law():
    assert cited('ligningslovens § 5 I denne lov', KNOWN) == {('ligningsloven', '5 I')}
    assert cited('momslovens § 4 I det tilfælde', KNOWN) == {('momsloven', '4')}
    assert cited('§ 3 i momsloven') == {('momsloven', '3')}


RULES = '''Kildeskattelovens § 1, stk. 1
"§ 1. Pligt til at svare indkomstskat, jf. statsskattelovens § 4, påhviler personer.
Stk. 2. Kursgevinstlovens § 4, stk. 2, finder tilsvarende anvendelse ved opgørelsen af den skattepligtige indkomst her."
Momsloven
§ 13. Følgende varer og ydelser er fritaget for afgift:
Af momslovens § 4, stk. 1, fremgår følgende:
Momsbekendtgørelsens § 30
§ 30. Dette er en bekendtgørelse.'''


def test_rules_block_takes_headings_and_quoted_openings_only():
    assert listed_in_rules(RULES) == {('kildeskatteloven', '1'), ('momsloven', '13'), ('momsloven', '4')}


def test_rules_block_heading_shapes():
    named_in_brackets = 'Uddrag af LBK nr. 824 af 28/04/2021 (Kildeskatteloven)\n§ 46. I forbindelse med udbetaling\n§ 48 E. Personer\nUddrag af BEK nr. 2104 af 23/11/2021 (Kildeskattebekendtgørelsen)\n§ 20. Indkomst'
    assert listed_in_rules(named_in_brackets) == {('kildeskatteloven', '46'), ('kildeskatteloven', '48 E')}
    lead_in = 'Momsfritagelsen i momslovens § 13, stk. 1, nr. 11, litra c, har følgende ordlyd:\n"Følgende varer er fritaget:'
    assert listed_in_rules(lead_in) == {('momsloven', '13')}
    bare_numbers = 'Fondsbeskatningsloven\n§ 1\nStk. 1. Skattepligt omfatter:\n1) fonde omfattet af lov om fonde,\n§ 2\n§ 3'
    assert listed_in_rules(bare_numbers) == {('fondsbeskatningsloven', s) for s in '123'}
    span = 'Kursgevinstlovens § 36 - 37\n§ 36\n§ 37'
    assert listed_in_rules(span) == {('kursgevinstloven', '36'), ('kursgevinstloven', '37')}
    formal_title = 'Lov om afgift af elektricitet:\n§ 1\n§ 2'
    assert listed_in_rules(formal_title, titles={'lov om afgift af elektricitet': 'elafgiftsloven'}) == {('elafgiftsloven', '1'), ('elafgiftsloven', '2')}


def test_lines_that_only_mention_a_provision_are_not_headings():
    statute = 'Fusionsskatteloven\n§ 14\nKapitel 1 finder tilsvarende anvendelse, når der ikke indgår et selskab som nævnt i selskabsskattelovens § 3, stk. 1, nr. 19, i fusionen:'
    assert listed_in_rules(statute) == {('fusionsskatteloven', '14')}
    circular = 'Uddrag af cirkulære nr. 129 af 04/07/1994 (Personskatteloven)\n§ 4'
    assert listed_in_rules(circular) == set()
    assert cited('Ved § 1, nr. 2 indsættes et nyt stk. 5 i ligningslovens § 9:') == {('ligningsloven', '9')}
    assert cited('om ændring af skattekontrolloven (ligningslovens § 7 P indføres ved lovens § 1, nr. 2) § 5') == {('ligningsloven', '7 P')}
    assert cited('jf. § 2, stk. 1, nr. 4 og 5, i kildeskatteloven') == {('kildeskatteloven', '2')}
