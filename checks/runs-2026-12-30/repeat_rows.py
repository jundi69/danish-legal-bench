"""Files for the repeat of the verdict-only training (2026-12-30). Run from the repo root.
  repeat_vetted.jsonl   the 1,395 rows of 29 December, unchanged          repeat_pool.jsonl   the pool rows without the fresh questions' rulings or near-copies of them
  repeat_fresh_prompts.jsonl   256 questions never trained on by these recipes' new runs and never scored (the 'fresh' rows of the Hugging Face dataset)
No test question is read."""
import collections, hashlib, json, re, sys
import pyarrow.parquet as pq
sys.path.insert(0, '.')
from danish_tax_rulings.task import messages  # noqa: E402
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]  # noqa: E731
S = '.pod/smoke/score/'; pool = {r['id']: r for r in L(S + 'verdict_pool.jsonl')}
fresh = [pool[r['id']] for r in pq.read_table('../../hf-danish-legal-bench/extra/train.parquet').to_pylist() if r['held_out'] == 'fresh']
cases = {r['source_eli'] for r in fresh}; words = lambda t: frozenset(re.findall(r'[a-zæøå]{3,}', t.lower())); jac = lambda a, b: len(a & b) / (len(a | b) or 1)  # noqa: E731
H = [(words(r['question']), words(r['context'])) for r in fresh]
near = lambda r: any(jac(q, h) >= .75 or jac(c, k) >= .9 for q, c in [(words(r['question']), words(r['context']))] for h, k in H)  # noqa: E731
v, p = L(S + 'verdict_train_vetted.jsonl'), L(S + 'verdict_train_pool.jsonl')
assert not cases & {r['ruling'] for r in v} and not any(near(pool[r['id']]) for r in v)
a = [r for r in p if r['ruling'] not in cases]; b = [r for r in a if not near(pool[r['id']])]
used = {r['id'] for n in ('rulings_items.jsonl', 'prompts_dyn.jsonl') for r in L(S + n)}; assert not used & {r['id'] for r in fresh}
def write(n, rows):
    with open(S + n, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('%-30s %5d rows | sha %s' % (n, len(rows), hashlib.sha256(open(S + n, 'rb').read()).hexdigest()[:16]))
write('repeat_vetted.jsonl', v); write('repeat_pool.jsonl', b); print('pool rows left out: same ruling as a fresh question', len(p) - len(a), ', near-copy', len(a) - len(b), '|', collections.Counter(r['messages'][-1]['content'] for r in b))
m = [(r, messages(r, 'rules')) for r in fresh]
write('repeat_fresh_prompts.jsonl', [{'id': r['id'], 'key': r['outcome_class'], 'ruling': r['source_eli'], 'system': x[0]['content'], 'user': x[1]['content']} for r, x in m]); print(collections.Counter(r['outcome_class'] for r in fresh), 'rulings', len(cases))
