"""Verdict-only training read by ranking: two adapters trained on the answer line alone, on 278 questions held out of both.

    python checks/runs-2026-12-27/readout_278.py        (repo root)

The read-outs were made on 2026-12-23: after the scoring prompt and a forced "Svar:", how much more likely is Ja than
Nej? No sampling. Questions: 220 older ones (2011-2014, 110 Ja, 110 Nej) and the 58 validation questions. Ranges: 2,000
redraws of whole rulings, seed 0. Word counting is the naive Bayes of summary_358.py, fitted on the 1,376 training
questions. The untuned model would not start an answer with "Svar:" by itself, so its own sampled answers stand beside it:
the share of Ja over three passes with the law handed over, a tie at one half where no pass gave an answer.
The read-outs and the 220 questions are in .pod/ and items/ on the machine that ran the sessions, not in
the repository.
"""
import glob, json, math, random, re
from collections import Counter, defaultdict
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]  # noqa: E731
B = '.pod/smoke/score/'
FILES = {'untuned': 'result_readout/x/out/readout/untuned', 'trained on 1,376 verdicts, 3 passes': 'result_readout/x/out/readout/answer-only',
         'trained on 1,099 verdicts, 3 passes': 'result_arm-u/out/out/readout/answer-only'}
raw = {n: L(B + f + '.jsonl') for n, f in FILES.items()}
key = {r['id']: r['key'].lower() for r in raw['untuned']}; old = [r['id'] for r in raw['untuned'] if r['set'] == 'old']
score = {n: {r['id']: round(8 * (r['lp_ja'] - r['lp_nej'])) for r in rows} for n, rows in raw.items()}  # steps of 1/8: the model's number format
item = {r['id']: r for f in sorted(glob.glob('items/auto_skat_v5_dyn*.jsonl')) + ['items/auto_skat_v4_sft_val.jsonl'] for r in L(f)}
train = L('items/auto_skat_v6_sft_train.jsonl')
assert not {item[i]['source_eli'] for i in key} & {r['source_eli'] for r in train}
words = lambda t: frozenset(re.findall(r'[a-zæøå]{3,}', t.lower()))  # noqa: E731
jac = lambda a, b: len(a & b) / (len(a | b) or 1)  # noqa: E731
T = [(words(r['question']), words(r['context'])) for r in train]
cnt = {'ja': Counter(), 'nej': Counter()}; n = Counter(r['outcome_class'] for r in train)
for r in train: cnt[r['outcome_class']].update(words(r['context'] + ' ' + r['question']))
vocab = {w for c in cnt.values() for w, k in c.items() if k >= 3}
score['word counting'] = {i: sum(math.log((cnt['ja'][w] + 1) / (n['ja'] + 2)) - math.log((cnt['nej'][w] + 1) / (n['nej'] + 2)) for w in words(item[i]['context'] + ' ' + item[i]['question']) & vocab) for i in key}
votes = defaultdict(list)
for s in (1, 2, 3):
    for f in (B + 'result_arm-t/out/out/results/v4-dyn-c-s%d/qwen3.5-9b-untuned.jsonl' % s, 'results/v4-val-c-s%d/qwen3.5-9b-untuned.jsonl' % s):
        for r in L(f):
            if r['answer']: votes[r['id']].append(r['answer'] == 'Ja')
score['untuned, its own sampled answers'] = {i: sum(votes[i]) / len(votes[i]) if votes[i] else 0.5 for i in key}
HEAD = re.compile(r'Spørgers?\s+(?:\w+\s+){0,3}opfattelse(?:\s+(?:og|ifølge)\b)', re.I)
def blemished(i):
    q, c = words(item[i]['question']), words(item[i]['context'])
    return bool(HEAD.search(item[i]['context'])) or any(jac(q, a) >= 0.75 or jac(c, b) >= 0.9 for a, b in T)


def auc(v, sub):
    pos, neg = [v[i] for i in sub if key[i] == 'ja'], [v[i] for i in sub if key[i] == 'nej']
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


sets = {'all 278': list(key), '220 older': old, 'all but near-copies of training questions and facts that hold the asker heading': [i for i in key if not blemished(i)]}
pairs = [(a, b) for a in list(FILES)[1:] for b in ('untuned', 'untuned, its own sampled answers', 'word counting')]
for name, sub in sets.items():
    print('%s (%d questions)' % (name, len(sub)))
    for k, v in score.items(): print('   ranking %.3f  %s' % (auc(v, sub), k))
    groups = defaultdict(list)
    for i in sub: groups[item[i]['source_eli']].append(i)
    groups = list(groups.values()); random.seed(0); draws = {p: [] for p in pairs}
    for _ in range(2000):
        z = [i for g in random.choices(groups, k=len(groups)) for i in g]; a = {k: auc(v, z) for k, v in score.items()}
        for p in pairs: draws[p].append(a[p[0]] - a[p[1]])
    for (a, b), d in draws.items(): d.sort(); print('   %s minus %s: %+.3f [%+.3f, %+.3f]' % (a, b, auc(score[a], sub) - auc(score[b], sub), d[50], d[1949]))
