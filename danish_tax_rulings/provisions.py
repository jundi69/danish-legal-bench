"""Read (law, §) pairs out of Danish legal text.

Two readers, for two different texts:

- `cited(text)`: every place the text names a law together with a § ("ligningslovens § 16 A, stk. 1", "§§ 3-5 i
  pensionsafkastbeskatningsloven", "LL § 7"). Used on a model's answer.
- `listed_in_rules(rules)`: the provisions a decision lists as its legal basis. A decision's rules block quotes the
  law, and the quoted law refers on to other provisions ("jf. kursgevinstlovens § 4"). Those onward references are in
  the statute, not in the agency's list, so this reader takes only the heading lines ("Kildeskattelovens § 1, stk. 1",
  "Af momslovens § 13 fremgår følgende:") and, under a heading that names a law, the lines that open a quoted section
  ("§ 13. ...").

A pair is (law, section): law is the everyday name in lower case ending in "loven" ("ligningsloven"), section is the
number with its letter if it has one ("16 A"). Subsections (stk., nr., litra) are dropped: other statute-citation
benchmarks score at this level too (GreekBar drops paragraph numbers; KoBLEX and NitiBench match section ids).
"""
import re

# Abbreviations in everyday use in Danish tax practice.
ABBREVIATIONS = {
    'LL': 'ligningsloven', 'SEL': 'selskabsskatteloven', 'ABL': 'aktieavancebeskatningsloven',
    'KSL': 'kildeskatteloven', 'SL': 'statsskatteloven', 'ML': 'momsloven', 'PBL': 'pensionsbeskatningsloven',
    'KGL': 'kursgevinstloven', 'VSL': 'virksomhedsskatteloven', 'FUL': 'fusionsskatteloven',
    'AL': 'afskrivningsloven', 'EBL': 'ejendomsavancebeskatningsloven', 'PSL': 'personskatteloven',
    'DBSL': 'dødsboskatteloven', 'BAL': 'boafgiftsloven', 'SFL': 'skatteforvaltningsloven',
    'SKL': 'skattekontrolloven', 'FBL': 'fondsbeskatningsloven', 'PAL': 'pensionsafkastbeskatningsloven',
    'VOL': 'virksomhedsomdannelsesloven', 'EVSL': 'ejendomsværdiskatteloven',
    'AMBL': 'arbejdsmarkedsbidragsloven', 'KBL': 'kulbrinteskatteloven', 'TSL': 'tonnageskatteloven',
}
# Everyday names that differ from the name the collection files a law under.
ALIASES = {
    'merværdiafgiftsloven': 'momsloven', 'kuldioxidafgiftsloven': 'co2afgiftsloven',
    'affaldsafgiftsloven': 'affalds- og råstofafgiftsloven', 'råstofafgiftsloven': 'affalds- og råstofafgiftsloven',
    'pesticidafgiftsloven': 'bekæmpelsesmiddelafgiftsloven', 'ølafgiftsloven': 'øl- og vinafgiftsloven',
    'vinafgiftsloven': 'øl- og vinafgiftsloven', 'ungeydelsesloven': 'børne- og ungeydelsesloven',
}
# "loven", "lovens" and the like name no law on their own.
GENERIC = {'loven', 'ændringsloven', 'skatteloven', 'afgiftsloven', 'særloven', 'hovedloven'}

LETTER = 'A-ZÆØÅa-zæøå'
LAW = rf'[{LETTER}][{LETTER}-]*lov(?:ens|en|s)?(?![{LETTER}])'
ABBR = '|'.join(sorted(ABBREVIATIONS, key=len, reverse=True))
NAME = rf'(?P<name>{LAW}|\b(?:{ABBR})\b)'
# One section number: digits, then a letter standing alone ("16 A", "2 a"). A lone small "i" is the preposition.
ONE = rf'\d+(?:\s?[A-ZÆØa-hj-zæø](?![{LETTER}]))?'
SECTIONS = (rf'(?P<sign>§§?)\s*(?P<secs>{ONE}(?:\s*(?:,|og|eller|samt|-|–|til)\s*(?:§\s*)?{ONE}'
            rf'(?!\.?\s*(?:pkt|stk|nr|litra)))*)')
BEFORE = re.compile(rf'{NAME}\s*,?\s*(?:\([^)§\n]{{0,90}}\)\s*,?\s*)?{SECTIONS}')
# Between the section and "i <law>" only the place inside the section may stand: "§ 2, stk. 1, nr. 4 og 5, i ...".
INSIDE = r'(?:,?\s*(?:stk\.|nr\.|litra|\d+\.\s*pkt\.)\s*(?:[0-9]+|[a-z]\b)?(?:\s*(?:,|og|-|–)\s*(?:[0-9]+|[a-z]\b))*)*'
AFTER = re.compile(rf'{SECTIONS}{INSIDE},?\s+i\s+{NAME}')


def canon_law(name):
    """'Ligningslovens' -> 'ligningsloven'; 'LL' -> 'ligningsloven'; None for words that name no law."""
    if name in ABBREVIATIONS:
        return ABBREVIATIONS[name]
    n = name.lower().replace('-', '')
    n = re.sub(r'lov(ens|en|s)?$', 'loven', n)
    n = ALIASES.get(n, n)
    return None if n in GENERIC else n


def canon_section(s):
    """'16a' / '16 a' / '16 A' -> '16 A'; '7' -> '7'."""
    m = re.match(r'(\d+)\s?([A-Za-zÆØæø])?$', s.strip())
    return f'{int(m.group(1))} {m.group(2).upper()}' if m.group(2) else str(int(m.group(1)))


def _sections(secs, plural):
    """'4 A og 4 B' -> ['4 A', '4 B']; '4-6' -> ['4', '5', '6']. After a single § sign only the first number is a
    section, unless a later one carries its own § sign ("§ 8 A og § 8 B") or closes a span ("§ 36 - 37"): in
    "§ 16, 3" the 3 is no section."""
    out, span = [], False
    for sign, one, dash in re.findall(rf'(§\s*)?({ONE})|(-|–|til)', secs):
        if dash:
            span = True
            continue
        if out and not plural and not sign and not span:
            break
        sec = canon_section(one)
        if span and out[-1].isdigit() and sec.isdigit() and 0 < int(sec) - int(out[-1]) <= 30:
            out.extend(str(k) for k in range(int(out[-1]) + 1, int(sec)))
        out.append(sec)
        span = False
    return out


def _check(law, sec, known):
    """With a table of each law's sections, a letter that makes no section of that law is dropped: "§ 5 I denne lov"
    reads as section 5, while "§ 5 I" stays where the law has a section 5 I."""
    if known is None or law not in known or sec in known[law]:
        return sec
    return sec.split(' ')[0]


def cited(text, known=None):
    """Every (law, section) the text names with the law beside the §. `known` maps a law to its section numbers."""
    out = set()
    for rx in (BEFORE, AFTER):
        for m in rx.finditer(text):
            law = canon_law(m.group('name'))
            if law:
                out |= {(law, _check(law, sec, known)) for sec in _sections(m.group('secs'), len(m.group('sign')) == 2)}
    return out


HEAD = re.compile(rf'^[\'"“”»«]?(?:Uddrag af |Af |I |Efter |Ifølge |Jf\. |Det fremgår af |Det følger af )?{NAME}')
OTHER_SOURCE = re.compile(r'bekendtgørelse|direktiv|forordning|overenskomst|cirkulære|vejledning|\blov (?:om|nr)\b', re.I)
# A line that opens a quoted section: "§ 13. Følgende ...", "§ 32" alone on its line, "§ 7, stk. 1. For en person ...".
QUOTED_SECTION = re.compile(rf'^[\'"“”»«\s]*§\s*({ONE})\s*(?:\.|:|$|,\s*stk\b)')
# What a heading may hold besides the law's name: the place in the law, and a lead-out such as "har følgende ordlyd".
PLACE = re.compile(
    rf'{LAW}|\b(?:{ABBR})\b|\([^)]*\)|§§?|\d+\s?[{LETTER}]?\b|\b(?:stk|nr|pkt|litra|jf|lbk|lovbekendtgørelse)\b\.?'
    r'|\b(?:og|eller|samt|til|af|i|efter|ifølge|uddrag|det|der|følger|fremgår|følgende|har|ordlyd|indhold|lyder'
    r'|således|bl\.a|blandt|andet|bestemmer|bestemmes|at|som|senere|ændringer|med|januar|februar|marts|april|maj'
    r'|juni|juli|august|september|oktober|november|december)\b', re.I)


def _is_heading(s):
    """A heading is a short line that opens with a law's name and says little more than where in the law."""
    if len(s) > 160 or not HEAD.match(s):
        return False
    rest = re.findall(rf'[{LETTER}]{{2,}}', PLACE.sub(' ', s))
    return len(rest) <= 2


NOT_A_LAW = re.compile(r'cirkulære|vejledning|direktiv|forordning', re.I)
# A line that hands over to quoted text: "... har følgende ordlyd:", "... blev formuleret således:".
LEAD_OUT = re.compile(r'\b(?:ordlyd|således|sålydende bestemmelse|følgende)(?: \([a-zæøå]+\))?:$')
NAMED_LAST = re.compile(rf'\(({LAW})\)[\s:.]*$')  # a line that closes with the law's name in brackets


def _is_title_line(s):
    """A line that can be a heading at all: short, opens with a capital, is not a numbered item or a "Stk.", and does
    not end as a sentence or a list item does. Quoted statute lines mostly fail one of these."""
    return (len(s) <= 200 and bool(re.match(r'[\'"“”»«]?[A-ZÆØÅ]', s)) and not re.match(r'[\'"“”»«]?Stk\b', s)
            and not s.rstrip('\'"“”»« ').endswith(('.', ',', ';')))


def _names_another_source(s):
    """A heading for something that is not a law here: an executive order, a directive, a treaty, a formal title.
    A line of quoted statute that merely mentions one ("1) fonde omfattet af lov om fonde,") is no heading."""
    return _is_title_line(s) and bool(OTHER_SOURCE.search(s))


def listed_in_rules(rules, known=None, titles=None):
    """The provisions a decision's rules block lists as its basis: see the module text for what counts.
    `titles` maps a law's formal title in lower case ("lov om afgift af elektricitet") to its everyday name, so a
    heading that gives the formal title is understood too."""
    out, current = set(), None
    for line in rules.split('\n'):
        s = line.strip()
        opened = QUOTED_SECTION.match(s)
        title = titles and titles.get(re.sub(r'^uddrag af ', '', s.strip('\'"“”»«:. ').lower()))
        if title:
            current = title
        elif opened:
            if current:
                out.add((current, _check(current, canon_section(opened.group(1)), known)))
        elif _is_heading(s):
            out |= cited(s, known)
            current = canon_law(HEAD.match(s).group('name')) or current
        elif _is_title_line(s) and NAMED_LAST.search(s) and not NOT_A_LAW.search(s):
            current = canon_law(NAMED_LAST.search(s).group(1)) or current  # "Uddrag af LBK nr. 824 af 28/04/2021 (Kildeskatteloven)"
        elif _is_title_line(s) and (HEAD.match(s) and s.endswith(':') or LEAD_OUT.search(s)):
            out |= cited(s, known)  # "Momsfritagelsen i momslovens § 13, stk. 1, nr. 11, litra c, har følgende ordlyd:"
        elif _names_another_source(s):
            current = None  # a quoted "§ 3." under an executive order or a directive belongs to no law here
    return out
