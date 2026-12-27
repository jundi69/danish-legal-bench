"""The prompts of the frozen-model probe: track "rules" for the 358 scoring questions and for every labelled training
question outside them. Run from the repo root. No test question is read. Writes .pod/smoke/score/probe_prompts.jsonl."""
import hashlib
import json
import sys

sys.path.insert(0, '.')
from danish_tax_rulings.task import messages  # noqa: E402

L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]  # noqa: E731
score = L('.pod/smoke/score/rulings_items.jsonl')
sid = {r['id'] for r in score}
src = {r['source_eli'] for r in score}
train = [r for f in ('items/auto_skat_v6_sft_train.jsonl', 'items/auto_skat_v6_more_train.jsonl') for r in L(f) if r['id'] not in sid]
assert len(score) == 358 and len({r['id'] for r in train}) == len(train) and not any('test' in r['id'] for r in score + train)
out = '.pod/smoke/score/probe_prompts.jsonl'
with open(out, 'w', encoding='utf-8', newline='\n') as f:
    for name, rows in (('score', score), ('train', train)):
        for r in rows:
            m = messages(r, 'rules')
            assert r.get('rules') and r['outcome_class'] in ('ja', 'nej') and r['case_decided'] < '2025'  # the test set is every decision from 2025 on
            f.write(json.dumps({'id': r['id'], 'set': name, 'key': r['outcome_class'], 'ruling': r['source_eli'], 'decided': r['case_decided'], 'shares_ruling_with_scoring': r['source_eli'] in src and name == 'train',
                                'system': m[0]['content'], 'user': m[1]['content']}, ensure_ascii=False) + '\n')
print('scoring', len(score), '| training', len(train), 'of which from rulings that hold no scoring question', sum(r['source_eli'] not in src for r in train),
      '| Ja share of training %.2f' % (sum(r['outcome_class'] == 'ja' for r in train) / len(train)), '| sha', hashlib.sha256(open(out, 'rb').read()).hexdigest()[:16])
