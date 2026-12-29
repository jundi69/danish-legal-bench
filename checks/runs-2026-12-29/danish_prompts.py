"""Prompt files for the Danish models (2026-12-28). Run from the repo root after .pod/smoke/danish/lengths.py.
The prompt is that of cause_base.jsonl, unchanged. The Mimir models were trained on 4,096 tokens; their makers also
evaluate two of them at 8,192. An answer gets 1,024 tokens. Writes, in .pod/smoke/score/:
  danish_8k.jsonl  questions that fit 8,192 tokens with every Mimir tokenizer, prompt and answer together
  danish_4k.jsonl  the part of those that fits 4,096: the shared set on which all models are compared"""
import collections, hashlib, json
S = '.pod/smoke/score/'
L = lambda p: [json.loads(l) for l in open(S + p, encoding='utf-8')]  # noqa: E731
base, measured = L('cause_base.jsonl'), {r['id']: r for r in L('verdict_score_prompts.jsonl')}
assert all((r['system'], r['user']) == (measured[r['id']]['system'], measured[r['id']]['user']) for r in base) and len(base) == 358
n = json.load(open('.pod/smoke/danish/lengths.json'))
mimir = [k for k in n if 'Mimir' in k and k.endswith('|358')]
assert len(mimir) == 5
for name, limit in (('danish_8k.jsonl', 8192), ('danish_4k.jsonl', 4096)):
    rows = [r for r in base if all(n[k][r['id']] + 1024 <= limit for k in mimir)]
    with open(S + name, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(name, len(rows), dict(collections.Counter(r['key'] for r in rows)), hashlib.sha256(open(S + name, 'rb').read()).hexdigest()[:16])
