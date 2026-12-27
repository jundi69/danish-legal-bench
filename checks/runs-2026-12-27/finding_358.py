"""Finding the law: how often an attempt opens a provision the agency listed and the question does not name.

    python checks/runs-2026-12-27/finding_358.py        (repo root)

Qwen3.5 9B with the statute tools on the 358 scoring questions, three passes; 250 of them have such a provision.
Per question the share of attempts is taken first, then the mean over questions (as tools/lookup_compare.py does).
The answers are in .pod/ on the machine that ran the sessions; the output is finding_358.txt beside this script.
"""
import glob, json, statistics

L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]  # noqa: E731
R = '.pod/smoke/score/result_%s/unpack%s/out/results/%s-s%d/*.jsonl'
ARMS = [('untuned', 'rulings2', '', 'rerun-lookup_must-untuned'), ('tuned, 96 examples', 'warm4', '', 'warm4-lookup_must-bal96'), ('tuned, 190 examples, training 1', 'warm4', '', 'warm4-lookup_must-bal190'),
        ('tuned, 343 examples', 'warm4', '', 'warm4-lookup_must-w343'), ('tuned, 420 examples, two teachers', 'warm5', '', 'warm5-lookup_must-big'),
        ('tuned, 402 examples, at most 6 rounds', 'warm[67]', '', 'warm6-lookup_must-open0'), ('tuned, 744 examples, training 1', 'warm[67]', '', 'warm6-lookup_must-full0'),
        ('tuned, 744 examples, training 3', 'warm[67]', '', 'warm6-lookup_must-full2'), ('after RL, 12 updates (start: 190 examples)', 'rlfull', '_out_from10', 'rlfull-lookup_must-u12')]
print('%-44s questions | opened one | opened all | cited recall | cited precision | look-ups an attempt' % 'setting')
for name, res, tail, run in ARMS:
    q = {}
    for s in (1, 2, 3):
        for f in glob.glob(R % (res, tail, run, s)):
            for r in L(f):
                q.setdefault(r['id'], []).append(r)
    un = {i: [p for p in v[0].get('listed') or [] if p not in (v[0].get('named_in_question') or [])] for i, v in q.items()}
    use = [i for i in q if un[i]]
    per = lambda f: 100 * statistics.fmean(statistics.fmean(f(r, i) for r in q[i]) for i in use)  # noqa: E731
    calls = statistics.fmean(len(r['calls']) if isinstance(r.get('calls'), list) else (r.get('calls') or 0) for v in q.values() for r in v)
    print('%-44s %9d | %9.1f%% | %9.1f%% | %11.1f%% | %14.1f%% | %19.1f' % (name, len(use), per(lambda r, i: float(any(p in r['opened'] for p in un[i]))),
          per(lambda r, i: float(all(p in r['opened'] for p in un[i]))), per(lambda r, i: r.get('cited_recall') or 0.0), per(lambda r, i: r.get('cited_precision') or 0.0), calls))
