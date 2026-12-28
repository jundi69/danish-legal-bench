"""Every scored setting of Qwen3.5 9B on the 358 scoring questions, in one table, from the stored answers.

    python checks/runs-2026-12-27/summary_358.py        (repo root; numpy not needed)

The answers are in .pod/ on the machine that ran the sessions and are not in the repository, so this script
documents how the table in the README was computed; its output is summary_358.txt beside it. Per setting: right
answers as the mean over the sampling passes, on all 358 and on the 249 questions whose ruling holds no training
question; how often an answer was given; how often it said Ja; and how well the share of Ja votes over three passes
ranks the questions (0.5 is a coin). Word counting is a naive Bayes on the words of facts and question, fitted on
training questions from rulings that hold no scoring question.
"""
import glob, json, math, re, statistics
from collections import Counter

L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]  # noqa: E731
score = L('.pod/smoke/score/rulings_items.jsonl')
ids = [r['id'] for r in score]; key = {r['id']: r['outcome_class'] for r in score}; sid = set(ids); src = {r['source_eli'] for r in score}
clean = [i for i in ids if i in set(json.load(open('.pod/clean_ids_249.json')))]
R = '.pod/smoke/score/result_%s/unpack%s/out/results/%s-s%d/*.jsonl'
ARMS = [('untuned, law handed over, no tools', 'warm8', '', 'think-rules-off'), ('untuned, law handed over, thinking on', 'warm8', '', 'think-rules-on'),
        ('untuned, statute tools', 'rulings2', '', 'rerun-lookup_must-untuned'),
        ('tuned, 96 examples', 'warm4', '', 'warm4-lookup_must-bal96'), ('tuned, 190 examples, training 1', 'warm4', '', 'warm4-lookup_must-bal190'),
        ('tuned, 190 examples, training 2', 'warm5', '', 'warm5-lookup_must-bal190s1'), ('tuned, 190 examples, training 3', 'warm5', '', 'warm5-lookup_must-bal190s2'),
        ('tuned, 292 examples', 'warm5', '', 'warm5-lookup_must-bal292'), ('tuned, 343 examples', 'warm4', '', 'warm4-lookup_must-w343'),
        ('tuned, 420 examples, two teachers', 'warm5', '', 'warm5-lookup_must-big'), ('tuned, 402 examples, at most 6 rounds', 'warm[67]', '', 'warm6-lookup_must-open0'),
        ('tuned, 744 examples, training 1', 'warm[67]', '', 'warm6-lookup_must-full0'), ('tuned, 744 examples, training 2', 'warm[67]', '', 'warm6-lookup_must-full1'),
        ('tuned, 744 examples, training 3', 'warm[67]', '', 'warm6-lookup_must-full2'),
        ('before RL (start adapter)', 'rlfull', '_out_from10', 'rlfull-lookup_must-start'), ('after RL, 12 updates', 'rlfull', '_out_from10', 'rlfull-lookup_must-u12')]


def said(r):
    if not r['answered']:
        return None
    return r['key'] if r['reward'] == 1 else ('nej' if r['key'] == 'ja' else 'ja')


def auc(v, sub):
    pos = [v[i] for i in sub if key[i] == 'ja']; neg = [v[i] for i in sub if key[i] == 'nej']
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


print('%-40s passes | right 358 | right 249 | answered | says Ja | ranking 358 | ranking 249' % 'setting')
for name, res, tail, run in ARMS:
    ps = [{r['id']: r for r in L(f)} for s in (1, 2, 3) for f in glob.glob(R % (res, tail, run, s))]
    ps = [p for p in ps if len(p) == 358 and set(p) == sid]  # a pass that was cut short is left out
    if not ps:
        print('%-40s no complete pass found' % name); continue
    right = lambda sub: 100 * statistics.fmean(p[i]['reward'] == 1 for p in ps for i in sub)  # noqa: E731
    v = {i: (lambda a: sum(x == 'ja' for x in a) / max(1, len(a)))([said(p[i]) for p in ps if said(p[i])]) for i in ids}
    a = [said(p[i]) for p in ps for i in ids]
    print('%-40s %6d | %8.1f%% | %8.1f%% | %7.1f%% | %6.1f%% | %11.3f | %11.3f' % (name, len(ps), right(ids), right(clean), 100 * statistics.fmean(x is not None for x in a),
          100 * statistics.fmean(x == 'ja' for x in a if x), auc(v, ids), auc(v, clean)))

train = [r for f in ('items/auto_skat_v6_sft_train.jsonl', 'items/auto_skat_v6_more_train.jsonl') for r in L(f) if r['id'] not in sid and r['source_eli'] not in src]
toks = lambda r: set(re.findall(r'[a-zæøå]{3,}', (r['context'] + ' ' + r['question']).lower()))  # noqa: E731
cnt = {'ja': Counter(), 'nej': Counter()}; n = Counter()
for r in train:
    n[r['outcome_class']] += 1; cnt[r['outcome_class']].update(toks(r))
vocab = {w for c in cnt.values() for w, k in c.items() if k >= 3}
w = {r['id']: sum(math.log((cnt['ja'][x] + 1) / (n['ja'] + 2)) - math.log((cnt['nej'][x] + 1) / (n['nej'] + 2)) for x in toks(r) & vocab) for r in score}
acc = lambda sub: 100 * statistics.fmean((w[i] > statistics.median(w[j] for j in sub)) == (key[i] == 'ja') for i in sub)  # noqa: E731
print('%-40s %6s | %8.1f%% | %8.1f%% | %8s | %7s | %11.3f | %11.3f   (fitted on %d training questions; the upper half is called Ja)' % (
    'word counting, no model', '-', acc(ids), acc(clean), '-', '-', auc(w, ids), auc(w, clean), len(train)))

# Paired with the untuned model in the same setting (statute tools): each tuned model minus the untuned model, with a
# 95% range from 2,000 redraws of whole rulings (seed 0). Twice: as scored, where an attempt without an answer line is
# wrong; and with such an attempt counted as half right, what a coin would get. The second takes out the part of a gain
# that comes from answering more often.
import random
random.seed(0)
by_ruling = {}
for r in score:
    by_ruling.setdefault(r['source_eli'], []).append(r['id'])
def per_question(res, tail, run, missing=0.0):
    ps = [{r['id']: r for r in L(f)} for s in (1, 2, 3) for f in glob.glob(R % (res, tail, run, s))]
    ps = [p for p in ps if len(p) == 358 and set(p) == sid]
    return {i: statistics.fmean((p[i]['reward'] == 1) if p[i]['answered'] else missing for p in ps) for i in ids}
def paired(a, b, sub):
    keep = set(sub); groups = [(sum(a[i] - b[i] for i in g), len(g)) for g in ([i for i in q if i in keep] for q in by_ruling.values()) if g]
    d = []
    for _ in range(2000):
        z = random.choices(groups, k=len(groups)); d.append(100 * sum(x for x, _ in z) / sum(n for _, n in z))
    d.sort()
    return '%+5.1f [%+5.1f, %+5.1f]' % (100 * statistics.fmean(a[i] - b[i] for i in sub), d[50], d[1949])
UNTUNED = ('rulings2', '', 'rerun-lookup_must-untuned')
print('\nright answers minus the untuned model with the same statute tools: as scored, on the 358 | on the 249 | missing answers counted as half right, on the 358 | on the 249')
tuned = [a for a in ARMS[3:] if a[0].startswith('tuned')]
q = {(a[0], m): per_question(*a[1:], m) for a in ARMS[3:] for m in (0.0, 0.5)}
base = {m: per_question(*UNTUNED, m) for m in (0.0, 0.5)}
for name, *_ in ARMS[3:]:
    print('%-40s %s' % (name, ' | '.join(paired(q[name, m], base[m], sub) for m in (0.0, 0.5) for sub in (ids, clean))))
mean = {m: {i: statistics.fmean(q[a[0], m][i] for a in tuned) for i in ids} for m in (0.0, 0.5)}
print('%-40s %s' % ('mean of the %d tuned models' % len(tuned), ' | '.join(paired(mean[m], base[m], sub) for m in (0.0, 0.5) for sub in (ids, clean))))
law = per_question(*ARMS[0][1:])
print('mean of the %d tuned models minus the untuned model with the law handed over, as scored: %s | on the 249 %s' % (len(tuned), paired(mean[0.0], law, ids), paired(mean[0.0], law, clean)))
for m, what in ((0.0, 'as scored'), (0.5, 'missing answers as half right')):
    a, b = (per_question('rlfull', '_out_from10', 'rlfull-lookup_must-' + x, m) for x in ('u12', 'start'))
    print('after RL minus its start adapter, %s: %s | on the 249 %s' % (what, paired(a, b, ids), paired(a, b, clean)))
print('word counting with its own cut (zero) instead of the middle of the scoring set: %.1f%% on the 358' % (100 * statistics.fmean((w[i] > 0) == (key[i] == 'ja') for i in ids)))
