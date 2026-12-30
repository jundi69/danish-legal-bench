"""Prompts for the missing-texts test (2026-12-29). The untuned 9B, no tools, the 358 scoring questions, applied law in the prompt.
  texts_cited.jsonl      + what the agency's reasoning cites or quotes and we hold: rulings, guidance, bill notes, EU judgments (an upper bound:
                         the reasoning is used to pick the texts, its own words are not shown)
  texts_cited_rulings.jsonl  the cited set with its rulings only, to see whether the other kinds add anything
  texts_found.jsonl      + what a keyword search finds from the question and facts alone: 5 rulings, 3 guidance passages, 2 bill passages
  texts_unrelated.jsonl  + the found texts of another question: same format, about the same length, other provisions (control)
Same heading and layout in all three. Every text is older than the question; the question's own ruling is never used.
Search settings were chosen on 300 training questions outside the scoring rulings (.pod/sources/dev_search.py). No test question is read."""
import collections, hashlib, json, re, sys
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '.pod/sources')
from store import Store, L
from danish_tax_rulings.rulings import AUTHORITIES, Rulings, provision_words
S = '.pod/smoke/score/'; it = L(S + 'rulings_items.jsonl'); base = {r['id']: r for r in L(S + 'cause_base.jsonl')}; Q = json.load(open('.pod/sources/quoted.json'))
assert len(it) == 358 and all(r['case_decided'] < '2025' for r in it)
G, B, R, EU = Store('guidance'), Store('bill'), Rulings(), L('.pod/sources/eu.jsonl'); by = {r['skm']: r for r in R.rows}
heads = lambda r: {p for p in provision_words(' '.join(re.findall(r'(?m)^[^\n]{0,160}', r['rules'])[:60]))}
norm = lambda s: re.sub(r'\s', '', s).strip('.')
SEC = re.compile(r'(?:vejledning|DJV|LV)[^\n]{0,60}?([A-ZÆØÅ]\s?\.(?:\s?[A-ZÆØÅ]\s?\.)?(?:\s?\d+\s?\.?)+)')
def ruling(s): x = by[s]; return ('ruling', s, 'Afgørelse %s (%s, %s): %s\n%s' % (s, AUTHORITIES.get(x['authority'], x['authority'] or ''), x['year'], (x['title'] or '').strip(), re.sub(r'\s+', ' ', x['summary'] or '').strip()[:1500]))
def guidance(i): x = G.rows[i]; return ('guidance', i, 'Skattemyndighedens vejledning, afsnit %s:\n%s' % (x['section'], x['text']))
def bill(i): x = B.rows[i]; return ('bill', i, 'Bemærkninger til lovforslag fremsat %s, %s:\n%s' % (x['date'], x['title'][:200], x['text']))
def eu(i): x = EU[i]; return ('eu', i, 'EU-Domstolen, sag C-%d/%s:\n%s' % (int(x['celex'][7:]), x['celex'][3:5], x['text']))
MON = {m: i + 1 for i, m in enumerate('januar februar marts april maj juni juli august september oktober november december'.split())}
DAY = r'(\d{1,2})[./]\s?(' + '|'.join(MON) + r'|\d{1,2})[/.\s-]*(\d{4})'
def day(m): return '%s-%02d-%02d' % (m[3], MON.get(m[2], 0) or int(m[2]), int(m[1]))
BILLS = {}
for i, x in enumerate(B.rows): BILLS.setdefault(x['bill'], (x['number'], x['date'], x['title'], []))[3].append(i)
LAWS = json.load(open('.pod/sources/laws.json', encoding='utf-8'))['laws']; tk = lambda s: re.sub(r'\W+', '', re.sub(r'^\s*(forslag til)?\s*', '', s.lower()))[:110]
def named(r):
    """Bills the reasoning names without quoting: "L 36 fremsat den 4. oktober 2000", "L 194 (1996/97)", "lov nr. 1835 af 8. december 2020"."""
    t, out = r['reasoning'] or '', set()
    for m in re.finditer(r'\b(?:L|LFF|LSF)\s?(?:nr\.?\s?)?(\d{1,3})\b(.{0,60})', t):
        n, rest = int(m[1]), m[2]; d = re.search(DAY, rest); y = re.search(r'(\d{4})\s?[/-]\s?(\d{2,4})', rest)
        for b, (num, date, title, _) in BILLS.items():
            if d and date == day(d) and num in (None, n): out.add(b)
            elif y and num == n and '%s-10' % y[1] <= date[:7] <= '%d-09' % (int(y[1]) + 1): out.add(b)
    if re.search(r'forarbejd|bemærkning|lovforslag', t):
        for m in re.finditer(r'[Ll]ov nr\.?\s?(\d+) af ' + DAY, t):
            d = day({3: m[4], 2: m[3], 1: m[2]})
            for l in LAWS:
                if l['date'] == d:
                    for b, (num, date, title, _) in BILLS.items():
                        if len(tk(l['title'])) > 40 and tk(title)[:90] == tk(l['title'])[:90] and date < d and int(d[:4]) - int(date[:4]) <= 1: out.add(b)
    return out
def found(r):
    q = r['question'] + ' ' + r['context'][:2000]; d, o, h = r['case_decided'], r['source_eli'], heads(r)
    return [ruling(x['skm']) for x, _ in R.search(q, d, o, 5)] + [guidance(i) for i, _ in G.search(q, d, o, 3, h, 3)] + [bill(i) for i, _ in B.search(q, d, o, 2, h, 3)]
def cited(r):
    q = Q.get(r['id'], []); g = [k for a, k, _ in q if a == 'guidance'][:3]; own, d = r['source_eli'], r['case_decided']
    if len(g) < 3:
        want = {norm(x) for x in SEC.findall(r['reasoning'] or '')}
        for i, _ in G.search(r['question'] + ' ' + r['context'][:2000], d, own, 200, heads(r), 3):
            if len(g) < 3 and G.rows[i]['section'] in want and i not in g: g.append(i)
    b = [k for a, k, _ in q if a == 'bill'][:3]; names = named(r); NAMED[r['id']] = sorted(names)
    if len(b) < 2 and names:
        ok = {i for x in names for i in BILLS[x][3]}; full = B.latest; B.latest = np.where(np.isin(np.arange(len(B.rows)), list(ok)), full, '9999-12-31')
        b += [i for i, _ in B.search(r['question'] + ' ' + r['context'][:2000], d, own, 2, heads(r), 3) if i not in b][:2 - len(b)]; B.latest = full
    return [ruling(s) for s in R.listed(r)[:5]] + [guidance(i) for i in g] + [bill(k) for k in b] + [eu(k) for a, k, _ in q if a == 'eu'][:3]
NAMED = {}
HEAD = 'Materiale fra før afgørelsen (ikke nødvendigvis relevant):'
def prompt(r, block):
    b = base[r['id']]; u = b['user']; i = u.rindex('\nSpørgsmål: '); return {**b, 'user': u[:i] + '\n' + HEAD + '\n' + '\n\n'.join(t for _, _, t in block) + '\n' + u[i:]}
F = {r['id']: found(r) for r in it}; C = {r['id']: cited(r) for r in it}; size = lambda b: sum(len(t) for _, _, t in b); U, used = {}, collections.Counter()
for r in it:  # the donor: an earlier question from another ruling with no provision in common, closest in length, used at most three times
    c = [x for x in it if x['case_decided'] <= r['case_decided'] and x['source_eli'] != r['source_eli'] and not heads(x) & heads(r) and used[x['id']] < 3 and F[x['id']]]
    c = c or [x for x in it if x['source_eli'] != r['source_eli'] and not heads(x) & heads(r) and all(k != 'ruling' or by[s]['latest'] < r['case_decided'] for k, s, _ in F[x['id']])]
    own = {(k, s) for k, s, _ in F[r['id']] + C[r['id']]}
    x = min(c, key=lambda x: (sum((k, s) in own for k, s, _ in F[x['id']]) > 0, abs(size(F[x['id']]) - size(F[r['id']])))); used[x['id']] += 1; U[r['id']] = [e for e in F[x['id']] if (e[0], e[1]) not in own]
W = lambda t: re.findall(r'[a-zæøå0-9]+', t.lower()); gr = lambda t: {tuple(w[i:i + 10]) for w in [W(t)] for i in range(len(w) - 9)}
rows = {}
CR = {q: [e for e in v if e[0] == 'ruling'] for q, v in C.items()}
for name, D in (('cited', C), ('cited_rulings', CR), ('found', F), ('unrelated', U)):
    rows[name] = [prompt(r, D[r['id']]) if D[r['id']] else base[r['id']] for r in it]; p = S + 'texts_%s.jsonl' % name
    with open(p, 'w', encoding='utf-8', newline='\n') as f:
        for x in rows[name]: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    n = [len(D[r['id']]) for r in it]; k = collections.Counter(a for b in D.values() for a in {e[0] for e in b}); s = sorted(size(D[r['id']]) for r in it)
    ov = [len(gr(' '.join(t for _, _, t in D[r['id']])) & (gr(r['reasoning'] or '') - gr(r['context']) - gr(r['rules']))) for r in it]; fx = [len(gr(' '.join(t for _, _, t in D[r['id']])) & gr(r['context'])) / max(1, len(gr(r['context']))) for r in it]
    print('%-10s questions with added text %d | texts per question median %d | characters median %d, max %d | by kind %s | shares a ten-word run with the reasoning in %d | holds over 20%% of the facts in %d | sha %s' % (name, sum(x > 0 for x in n), sorted(n)[179], s[179], s[-1], dict(k), sum(x >= 3 for x in ov), sum(x > .2 for x in fx), hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]))
json.dump({n: {q: [[a, str(b)] for a, b, _ in v] for q, v in D.items()} for n, D in (('cited', C), ('cited_rulings', CR), ('found', F), ('unrelated', U))}, open(S + 'texts_used.json', 'w'))
hit = [r for r in it if R.listed(r)]; late = lambda k, s, d: (by[s]['latest'] if k == 'ruling' else G.rows[s]['latest'] if k == 'guidance' else B.rows[s]['date'] if k == 'bill' else EU[s]['date']) >= d
print('bills named without a quote: found for %d questions' % sum(bool(v) for v in NAMED.values()), '| texts not older than the question, any set:', sum(late(k, s, r['case_decided']) for D in (C, F, U) for r in it for k, s, _ in D[r['id']]))
print('found: a cited ruling among the five for %.1f%% of %d' % (100 * sum(bool({s for k, s, _ in F[r['id']] if k == 'ruling'} & set(R.listed(r))) for r in hit) / len(hit), len(hit)))
print('unrelated: texts shared with the question\'s own found or cited texts', sum(len({(a, b) for a, b, _ in U[q]} & {(a, b) for a, b, _ in F[q] + C[q]}) for q in U), '| any ruling dated after the question', sum(k == 'ruling' and by[s]['latest'] >= r['case_decided'] for r in it for k, s, _ in U[r['id']]))
