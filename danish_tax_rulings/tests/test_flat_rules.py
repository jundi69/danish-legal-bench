from danish_tax_rulings.flat_rules import listed_in_flat_rules
from danish_tax_rulings.provisions import listed_in_rules

FLAT = ('Ligningslovens § 16. stk. 1 Ved opgørelsen af den skattepligtige indkomst medregnes tilskud, jf. statsskattelovens §§ 4-6, '
        'når godet modtages som led i et ansættelsesforhold. Aktieavancebeskatningslovens (ABL) § 4 B, stk. 1: Ved koncernselskabsaktier '
        'forstås aktier efter selskabsskattelovens (SEL) § 31. ABL § 4 A, stk. 1: "Ved datterselskabsaktier forstås ..."')


def test_one_line_rules_block_takes_headings_not_onward_references():
    assert listed_in_rules(FLAT) == set()  # the line reader finds no heading line in a block without line breaks
    assert listed_in_flat_rules(FLAT) == {('ligningsloven', '16'), ('aktieavancebeskatningsloven', '4 B'), ('aktieavancebeskatningsloven', '4 A')}


def test_abbreviation_counts_only_where_a_sentence_opens():
    assert listed_in_flat_rules('Det følger af praksis, at LL § 7 H ikke finder anvendelse.') == set()
    assert listed_in_flat_rules('Der er tale om løn. LL § 7 H: "Stk. 1 ..."') == {('ligningsloven', '7 H')}
