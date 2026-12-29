"""Rows for the two-arm verdict-only training (2026-12-27): the prompt and the answer line, nothing else.
Run from the repo root. Reads .pod/smoke/score/verdict_pool.jsonl (verdict_pool.py). Writes, in .pod/smoke/score/:
  verdict_train_vetted.jsonl   the 1,395 questions from 2015-2024 that were already vetted, all with law text
  verdict_train_pool.jsonl     the pool without qualified answers, shuffled (seed 0)
  verdict_val.jsonl            the 58 validation questions, for the logged loss only
  verdict_score_prompts.jsonl  the 358 scoring questions as read-out prompts (law handed over)
  verdict_old_prompts.jsonl    the 220 older check questions (2011-2014) of the 23 December read-out, same wording
The pool arm holds no ruling of the 220 and no near-copy of one (changed 2026-12-28, before any run: 358 questions alone
cannot resolve the gain an earlier answer-only adapter showed on the 220).
A question with law text gets the "rules" wording (facts and applied law), one without gets the "closed" wording
(facts only), both as danish_tax_rulings.task.messages builds them. No test question is read."""
import hashlib, json, random, re, sys
sys.path.insert(0, '.')
from danish_tax_rulings.task import messages  # noqa: E402
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]  # noqa: E731
score = L('.pod/smoke/score/rulings_items.jsonl'); src = {r['source_eli'] for r in score}
pool = L('.pod/smoke/score/verdict_pool.jsonl')
val_ids = {r['id'] for r in L('items/auto_skat_v4_sft_val.jsonl')}; val = [r for r in score if r['id'] in val_ids]
assert len(score) == 358 and len(val) == 58 and not any(r['source_eli'] in src for r in pool) and all(r['case_decided'] < '2025' for r in pool + score)
def row(r):
    m = messages(r, 'rules' if r.get('rules') else 'closed')
    return {'id': r['id'], 'ruling': r['source_eli'], 'wording': 'rules' if r.get('rules') else 'closed', 'messages': m + [{'role': 'assistant', 'content': 'Svar: ' + r['outcome_class'].capitalize()}]}
S = '.pod/smoke/score/'
def write(name, rows):
    with open(S + name, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('%-30s %5d rows | sha %s' % (name, len(rows), hashlib.sha256(open(S + name, 'rb').read()).hexdigest()[:16]))
vetted = [row(r) for r in pool if r['era'] == '2015-2024 vetted']
# Qualified answers ("Ja, se dog ...") stay out of the paid arm: the scoring set has plain answers only. Decided 2026-12-27
# after a free word-count check on the scoring set ranked the pool better without them (0.644 against 0.632).
P = L('.pod/smoke/score/prompts_dyn.jsonl'); items = {r['id']: r for r in L('items/auto_skat_v5_dyn_sft_train.jsonl')}
old = [items[p['id']] for p in P]; old_src = {r['source_eli'] for r in old}
assert len(old) == 220 and not {r['id'] for r in old} & {r['id'] for r in score}
assert all((p['system'], p['user']) == tuple(m['content'] for m in messages(r, 'rules')) for p, r in zip(P, old))  # the same prompts as on 23 December
words = lambda t: frozenset(re.findall(r'[a-zæøå]{3,}', t.lower()))  # noqa: E731
jac = lambda a, b: len(a & b) / (len(a | b) or 1)  # noqa: E731
held = [(words(r['question']), words(r['context'])) for r in old]
def near(r):
    q, c = words(r['question']), words(r['context'])
    return any(jac(q, hq) >= 0.75 or jac(c, hc) >= 0.90 for hq, hc in held)
paid = [r for r in pool if not r['qualified'] and r['source_eli'] not in old_src]; n = len(paid); paid = [r for r in paid if not near(r)]
print('pool arm: left out for the 220 older questions', sum(not r['qualified'] for r in pool) - n, 'of the same rulings,', n - len(paid), 'near-copies; vetted rows near one of the 220:', sum(near(r) for r in pool if r['era'] == '2015-2024 vetted'))
allrows = [row(r) for r in paid]; random.Random(0).shuffle(allrows)
write('verdict_train_vetted.jsonl', vetted); write('verdict_train_pool.jsonl', allrows); write('verdict_val.jsonl', [row(r) for r in val])
write('verdict_score_prompts.jsonl', [{'id': r['id'], 'key': r['outcome_class'], 'system': messages(r, 'rules')[0]['content'], 'user': messages(r, 'rules')[1]['content']} for r in score])
write('verdict_old_prompts.jsonl', [{'id': r['id'], 'key': r['outcome_class'], 'system': messages(r, 'rules')[0]['content'], 'user': messages(r, 'rules')[1]['content']} for r in old])
print('pool wording: rules', sum(r['wording'] == 'rules' for r in allrows), '| closed', sum(r['wording'] == 'closed' for r in allrows))
