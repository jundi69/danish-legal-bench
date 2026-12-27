"""One benchmark question as a task, in six tracks, and how an attempt is scored.

The tracks differ only in what law the model is given:

- "rules": the rules the agency applied are handed over. This is prompt p2 of tools/run_models.mjs, word for word, so
  results stay comparable with every run scored so far. It is the ceiling for the other tracks.
- "closed": no law at all (prompt p2 as it reads for an item without rules). The floor.
- "paste": no tools; one keyword search with the facts and the question is run for the model and its five best
  sections are pasted into the prompt. The usual retrieve-once baseline.
- "lookup": the model gets three tools over the statute collection and has to find the provisions itself.
- "lookup_must": the same with one more sentence in the prompt, which demands at least one section read before the
  answer. In the first trial the untuned model answered three of four questions without touching a tool; this track
  shows how much of that is wording.
- "lookup_rulings": lookup_must plus two tools over earlier rulings (danish_tax_rulings/rulings.py), because the
  council decides by its earlier practice and not by the statute alone. Only rulings older than the question are shown.

These are the rows published tool-use work reports beside a trained agent: no tools, single-shot retrieval, the gold
documents, and the untrained model with the same tools (for example arXiv 2510.24126, table 1).

Scoring. The reward is the same in every track: 1 if the last "Svar: Ja/Nej" line matches the agency's outcome, else
0; no answer line is wrong. Everything else is a metric that is logged and not rewarded:

- found: the share of the agency's listed provisions that a tool showed the model, as a search hit or a section read.
- read: the share the model opened with law_read_section. A hit shows only a section's first 240 characters.
- all_found: 1 if every listed provision was shown.
- cited_precision, cited_recall: the provisions the answer names, against the agency's list. Both sides count only
  provisions the collection holds, so naming a real provision of a law outside it is not held against the answer.

Citations are measured and not rewarded on purpose. The agency's list is broad (it quotes what it considered, not only
what decided the case), and rewards on citations have been gamed in published work: a "cited statutes are real" term
rose from 0.54 to 0.93 under GRPO while the count of correct statutes stood still (arXiv 2611.15346, table 7).
"""
import re

from danish_tax_rulings.provisions import cited, listed_in_rules

TRACKS = ('rules', 'closed', 'paste', 'lookup', 'lookup_must', 'lookup_rulings', 'lookup_rulings_top')
RULING_TRACKS = ('lookup_rulings', 'lookup_rulings_top')  # the look-up tracks with the ruling tools on top
# An upper bound, not a score: every ruling_search first shows the rulings the council's own reasoning cites, which is
# the answer key's side of the question. It says what a perfect search could give at most. Its attempts are never
# training rows: the converter and the reward step refuse them.
UPPER_BOUND_TRACKS = ('lookup_rulings_top',)
LOOKUP_TRACKS = ('lookup', 'lookup_must') + RULING_TRACKS  # the tracks in which the model gets the tools
MAX_TURNS = 10  # model calls that may ask for tools; the multi-turn legal search paper found 2 too few to learn from
RULING_HITS = 10  # rulings a ruling_search shows; on unused training questions the cited ruling is in the first 5 for 32% and in the first 10 for 44%
# Version of the look-up prompt and loop, written into every result row.
# 1 (first run, 2026-12-24): the model was not told its limit, and at the limit it was only barred from calling. It
#   was then usually in the middle of starting another search, the server removed that text, and no answer was left
#   (20 of 21 forced answers in the first sample). The "Bestemmelser:" line had no cap and sometimes ran on as an
#   endless list of section numbers.
# 2: the prompt states the limit, the model is told when it is reached, and the list is capped at five.
# 3 (2026-12-25): 10 rounds, not 8, on every look-up track, and ruling_search shows 10 rulings, not 5. With the ruling
#   tools on top of the statute tools, 90% of the untuned model's attempts and 30% of the tuned model's ran out at 8.
LOOKUP_VERSION = 3
LAST_CALL = ('Du har brugt alle dine opslag. Svar nu uden flere opslag: begrund kort, skriv linjen "Bestemmelser:", og '
             'afslut med en linje, der kun består af "Svar: Ja" eller "Svar: Nej".')
ANSWER = re.compile(r'svar\**\s*:\s*\**\s*(ja|nej)\b', re.I)
RULINGS_ASK = ('Skatterådet følger sin tidligere praksis. Tidligere afgørelser kan du søge i med ruling_search og læse med ruling_read; '
               'kun afgørelser fra før afgørelsesdatoen vises. Henvis til dem med SKM-nummer i begrundelsen. ')
CLOSING = 'afslut med en linje, der kun består af "Svar: Ja" eller "Svar: Nej".'
TOOLS = [
    {'type': 'function', 'function': {
        'name': 'law_search',
        'description': 'Søg med ord i skattelovgivningen, som den gjaldt på afgørelsesdatoen. Giver de 5 bedste paragraffer med lov, paragrafnummer og begyndelsen af teksten.',
        'parameters': {'type': 'object', 'properties': {'query': {'type': 'string', 'description': 'Søgeord, fx "fradrag renteudgifter koncernforbundne selskaber"'}}, 'required': ['query']}}},
    {'type': 'function', 'function': {
        'name': 'law_list_sections',
        'description': 'Vis en lovs paragraffer med de første ord af hver.',
        'parameters': {'type': 'object', 'properties': {'law': {'type': 'string', 'description': 'Lovens navn, fx "ligningsloven"'}}, 'required': ['law']}}},
    {'type': 'function', 'function': {
        'name': 'law_read_section',
        'description': 'Læs en paragrafs fulde tekst. Lange paragraffer kommer i dele; bed om næste del med part.',
        'parameters': {'type': 'object', 'properties': {
            'law': {'type': 'string', 'description': 'Lovens navn, fx "ligningsloven"'},
            'section': {'type': 'string', 'description': 'Paragrafnummer, fx "16" eller "16 A"'},
            'part': {'type': 'integer', 'description': 'Hvilken del af en lang paragraf (1 er den første)'}}, 'required': ['law', 'section']}}},
]
RULING_TOOLS = [
    {'type': 'function', 'function': {
        'name': 'ruling_search',
        'description': 'Søg med ord i tidligere afgørelser fra Skatterådet, Landsskatteretten, domstolene m.fl. fra før afgørelsesdatoen. Giver de 5 bedste med SKM-nummer, dato eller år, myndighed, titel og begyndelsen af resuméet.',
        'parameters': {'type': 'object', 'properties': {'query': {'type': 'string', 'description': 'Søgeord, fx "fradrag renteudgifter koncernforbundne selskaber"'}}, 'required': ['query']}}},
    {'type': 'function', 'function': {
        'name': 'ruling_read',
        'description': 'Læs en tidligere afgørelse. Teksten kommer i dele; bed om en anden del med part.',
        'parameters': {'type': 'object', 'properties': {
            'skm': {'type': 'string', 'description': 'Afgørelsens SKM-nummer, som ruling_search viser det'},
            'part': {'type': 'integer', 'description': 'Hvilken del af afgørelsen (1 er den første)'}}, 'required': ['skm']}}},
]


def tools_for(track):
    """The tool descriptions sent to the model in a look-up track."""
    return TOOLS + RULING_TOOLS if track in RULING_TRACKS else TOOLS


def pasted(item, collection, k=5):
    """What the "paste" track adds to the prompt: the k best sections for facts + question, and their [law, section]."""
    hits = collection.search(item['context'] + ' ' + item['question'], item['case_decided'], k)
    text = '\n\n'.join(collection.read_text(r['law'], r['section'], item['case_decided']) for r, _ in hits)
    return text, [[r['law'], r['section']] for r, _ in hits]


def messages(item, track, collection=None):
    """The system and user message for an item. Track "rules" is prompt p2 unchanged; "closed" is p2 without rules."""
    facts = [f"Myndighed: {item['authority']}", '', 'Sagens omstændigheder:', item['context']]
    ask = ['', f"Spørgsmål: {item['question']}"]
    short = ['', 'Svar med Ja eller Nej. Du må gerne begrunde kort først, men ' + CLOSING]
    if track in ('rules', 'closed'):
        rules = item.get('rules') if track == 'rules' else None
        system = ('Du er en erfaren dansk jurist. '
                  + ('Du får de faktiske omstændigheder i en konkret sag og de regler, myndigheden anvendte. ' if rules
                     else 'Du får de faktiske omstændigheder i en konkret sag. ')
                  + 'Afgør spørgsmålet, som myndigheden afgjorde det.')
        user = '\n'.join(facts + (['', 'Anvendte regler:', rules] if rules else []) + ask + short)
    elif track == 'paste':
        system = ('Du er en erfaren dansk jurist. Du får de faktiske omstændigheder i en konkret sag og nogle lovbestemmelser, '
                  'som en automatisk ordsøgning har fundet; de kan være uden betydning for sagen. Afgør spørgsmålet, som '
                  'myndigheden afgjorde det.')
        user = '\n'.join(facts + ['', 'Bestemmelser fundet ved ordsøgning:', pasted(item, collection)[0]] + ask + short)
    elif track in LOOKUP_TRACKS:
        system = ('Du er en erfaren dansk jurist. Du får de faktiske omstændigheder i en konkret sag. Reglerne får du '
                  'ikke: dem finder du selv med værktøjerne. Afgør spørgsmålet, som myndigheden afgjorde det.')
        user = '\n'.join([facts[0], f"Afgørelsesdato: {item['case_decided']}"] + facts[1:] + ask + [
            '', 'Slå de relevante bestemmelser op med værktøjerne, før du svarer: law_search søger med ord, '
            'law_list_sections viser en lovs paragraffer, og law_read_section læser en paragraf. Lovene vises, '
            f'som de gjaldt på afgørelsesdatoen. Du har højst {MAX_TURNS} runder med opslag; stop, når du har det, du skal bruge. ' + ('Du skal læse mindst én bestemmelse med law_read_section, før du svarer; '
            'svar ikke ud fra hukommelsen alene. ' if track != 'lookup' else '') + (RULINGS_ASK if track in RULING_TRACKS else '') + 'Begrund kort. Skriv derefter en linje "Bestemmelser:" med højst fem bestemmelser, '
            'du bygger på, som lov og paragraf adskilt af semikolon (fx "Bestemmelser: ligningsloven § 16; momsloven § 13"), og '
            + CLOSING])
    else:
        raise ValueError(f'unknown track: {track}')
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def parse_answer(text):
    """'ja', 'nej' or None. The last answer line wins; a bare Ja or Nej as the whole reply counts too."""
    found = ANSWER.findall(text or '')
    if found:
        return found[-1].lower()
    bare = re.sub(r'[.!*"]', '', (text or '').strip()).lower()
    return bare if bare in ('ja', 'nej') else None


def listed(item, collection):
    """The provisions the agency lists that the collection holds, as a sorted list of [law, section]."""
    pairs = listed_in_rules(item.get('rules', ''), collection.known, collection.titles)
    return sorted([law, sec] for law, sec in pairs if sec in collection.known.get(law, ()))


def call_tool(collection, date, name, args, shown, read):
    """Run one tool call and return the text for the model. `shown` collects every [law, section] a tool showed the
    model, `read` the ones it opened in full."""
    try:
        if name == 'law_search':
            hits = collection.search(str(args['query']), date)
            shown.extend([r['law'], r['section']] for r, _ in hits)
            return collection.hits_text(hits)
        if name == 'law_list_sections':
            return collection.sections_text(str(args['law']), date)
        if name == 'law_read_section':
            text = collection.read_text(str(args['law']), args['section'], date, args.get('part', 1))
            law = collection.law(str(args['law']))
            if law and text.startswith(f'{law} § '):  # a section was found: its first line is "<law> § <number>"
                pair = [law, text[len(law) + 3:].split('\n')[0].split(' (')[0]]
                shown.append(pair)
                read.append(pair)
            return text
    except (KeyError, TypeError, ValueError) as e:
        return f'Fejl i kaldet til {name}: {type(e).__name__}: {e}. Tjek argumenterne.'
    return f'Ukendt værktøj: {name}. Brug law_search, law_list_sections eller law_read_section.'


def call_ruling_tool(rulings, item, name, args, shown, opened, first=()):
    """The same for the ruling tools. The time rule and the ban on the question's own ruling sit in `rulings`, which gets
    the decision date and the question's own document with every call. `shown` and `opened` collect SKM numbers.
    `first` (upper-bound track only): SKM numbers a search shows before its own hits."""
    date, own = item['case_decided'], item['source_eli']
    try:
        if name == 'ruling_search':
            hits = rulings.search(str(args['query']), date, own, RULING_HITS)
            if first:
                hits = ([(r, 0.0) for r in rulings.rows if r['skm'] in first] + [h for h in hits if h[0]['skm'] not in first])[:RULING_HITS]
            shown.extend(r['skm'] for r, _ in hits)
            return rulings.hits_text(hits)
        if name == 'ruling_read':
            row, text = rulings.read(str(args['skm']), date, own, args.get('part', 1))
            if row:
                shown.append(row['skm'])
                opened.append(row['skm'])
            return text
    except (KeyError, TypeError, ValueError) as e:
        return f'Fejl i kaldet til {name}: {type(e).__name__}: {e}. Tjek argumenterne.'
    return f'Ukendt værktøj: {name}. Brug {", ".join(t["function"]["name"] for t in TOOLS + RULING_TOOLS)}.'


def is_failure(result):
    """Whether a tool's reply reports a call that could not be carried out: bad arguments, an unknown tool, an unknown law."""
    return result.startswith(('Fejl', 'Ukendt', 'Ugyldigt'))


def score(reply, answer, gold=None, shown=(), read=(), known=None):
    """The reward and the metrics for one attempt. `gold` is the agency's list; without one the look-up numbers are absent."""
    got = parse_answer(reply)
    out = {'reward': float(got == answer), 'answered': float(got is not None)}
    if gold:
        want = {tuple(p) for p in gold}
        named = cited(reply or '', known)
        if known is not None:  # the list holds only provisions in the collection, so the answer is held to the same
            named = {(law, sec) for law, sec in named if sec in known.get(law, ())}
        seen = want & {tuple(p) for p in shown}
        out['found'] = len(seen) / len(want)
        out['all_found'] = float(seen == want)
        out['read'] = len(want & {tuple(p) for p in read}) / len(want)
        out['cited_recall'] = len(want & named) / len(want)
        out['cited_precision'] = len(want & named) / len(named) if named else 0.0
        out['cited'] = len(named)
    return out
