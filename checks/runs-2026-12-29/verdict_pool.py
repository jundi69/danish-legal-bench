"""One pool of labelled questions for verdict-only training, from every ruling we hold (built 2026-12-27).
Run from the repo root. Reads only training-side files; no test question. Writes .pod/smoke/score/verdict_pool.jsonl.
  2015-2024  items/auto_skat_v7_train_loose_law.jsonl (tools/build_auto_items.mjs --qualified --pointer-answers
             --max-chars 60000, then add_law_text.mjs); the 1,411 questions already vetted keep their own rows.
  2006-2014  items/auto_skat_v7_dyn_loose.jsonl (tools/dynaword_skat_loose.py) and the strict rows of
             items/auto_skat_v5_dyn_train_all.jsonl, the latter with the facts cut at the asker's-view heading.
Left out: every ruling that holds a scoring question; labels read from the agency's recommendation instead of the
answer list; facts that hold a heading or phrase of the agency's or the council's section."""
import collections, hashlib, json, re
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]  # noqa: E731
score = L('.pod/smoke/score/rulings_items.jsonl'); src = {r['source_eli'] for r in score}
ASK = re.compile(r'Spørgers?\s+(?:\w+\s+){0,3}opfattelse(?:\s+(?:og|ifølge)\b)', re.I)       # the asker's-view heading
HEAD = re.compile(r'^\s*(Begrundelse|Indstilling|Lovgrundlag|Praksis|Retspraksis)\s*:?\s*$', re.M)  # a heading of the agency's section on its own line (added 2026-12-28)
BAD = re.compile(r'indstilling og begrundelse|Skatterådets afgørelse|besvares med|Skatterådet tiltræder|SKAT indstiller|Skattestyrelsen indstiller', re.I)
old = {r['id']: r for f in ('items/auto_skat_v6_sft_train.jsonl', 'items/auto_skat_v6_more_train.jsonl') for r in L(f)}
law = {r['id']: r for r in L('items/auto_skat_v7_train_loose_law.jsonl')}
pool, why = [], collections.Counter()
def add(r, era, rules):
    if r['source_eli'] in src: why['ruling holds a scoring question'] += 1; return
    if r.get('label_from') == 'indstilling': why['label from the recommendation'] += 1; return
    facts = r['context']
    m = ASK.search(facts)
    if m and era == 'old strict': facts = facts[:m.start()].rstrip(); why['facts cut at the asker heading'] += 1
    if HEAD.search(facts): why['agency heading in the facts'] += 1; return
    if BAD.search(facts): why['agency or council phrase in the facts'] += 1; return
    if len(facts) < 200: why['facts under 200 characters'] += 1; return
    pool.append({'id': r['id'], 'era': era, 'source_eli': r['source_eli'], 'case_decided': r['case_decided'], 'authority': r.get('authority', 'Skatterådet'),
                 'question': r['question'], 'context': facts, 'rules': rules or '', 'outcome_class': r['outcome_class'], 'qualified': bool(r.get('qualified'))})
for r in L('items/auto_skat_v7_train_loose.jsonl'):
    if r['id'] in old: add(old[r['id']], '2015-2024 vetted', old[r['id']].get('rules'))
    else: add(r, '2015-2024 new', (law.get(r['id']) or {}).get('rules'))
v5 = L('items/auto_skat_v5_dyn_train_all.jsonl'); v5law = {r['id']: r for r in L('items/auto_skat_v5_dyn_train_law.jsonl')}
for r in v5: add(r, 'old strict', (v5law.get(r['id']) or {}).get('rules'))
for r in L('items/auto_skat_v7_dyn_loose.jsonl'): add(r, 'old loose', '')
# Near-copies of a scoring or test question go out too: the builder's cluster rule (identical facts, or question word
# sets that overlap by 75% or more), plus facts whose word sets overlap by 90% or more. The test file is read here by
# script only, for this exclusion; nothing of it is printed but counts.
words = lambda t: frozenset(re.findall(r'[a-zæøå]{3,}', t.lower()))  # noqa: E731
jac = lambda a, b: len(a & b) / (len(a | b) or 1)  # noqa: E731
held = [(r['id'], 'scoring', words(r['question']), words(r['context']), r['context']) for r in score] + \
       [(r['id'], 'test', words(r['question']), words(r['context']), r['context']) for r in L('items/auto_skat_v4_test_law.jsonl')]
near = collections.Counter(); keep = []
for r in pool:
    q, f = words(r['question']), words(r['context'])
    hit = next((h for h in held if h[4] == r['context'] or jac(q, h[2]) >= 0.75 or jac(f, h[3]) >= 0.90), None)
    if hit: near[hit[1] + ' ' + r['era']] += 1; why['near-copy of a %s question' % hit[1]] += 1
    else: keep.append(r)
print('near-copies removed:', dict(near))
pool = keep
assert len({r['id'] for r in pool}) == len(pool) and all(r['case_decided'] < '2025' for r in pool)
out = '.pod/smoke/score/verdict_pool.jsonl'
with open(out, 'w', encoding='utf-8', newline='\n') as f:
    for r in pool: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('pool', len(pool), '| Ja', sum(r['outcome_class'] == 'ja' for r in pool), '| Nej', sum(r['outcome_class'] == 'nej' for r in pool), '| rulings', len({r['source_eli'] for r in pool}),
      '| with law text', sum(bool(r['rules']) for r in pool), '| qualified', sum(r['qualified'] for r in pool), '| sha', hashlib.sha256(open(out, 'rb').read()).hexdigest()[:16])
for era, n in sorted(collections.Counter(r['era'] for r in pool).items()):
    sub = [r for r in pool if r['era'] == era]
    print('   %-18s %5d | Nej %4d | with law %4d | qualified %4d' % (era, n, sum(r['outcome_class'] == 'nej' for r in sub), sum(bool(r['rules']) for r in sub), sum(r['qualified'] for r in sub)))
print('left out or changed:', dict(why))
print('scoring questions whose facts hold the asker heading or an agency phrase:', sum(bool(ASK.search(r['context'])) for r in score), sum(bool(BAD.search(r['context'])) for r in score),
      '| same for the 1,411 vetted:', sum(bool(ASK.search(r['context'])) for r in pool if r['era'] == '2015-2024 vetted'))
