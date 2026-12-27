"""Finding the law: what the model reads, measured against the provisions the agency itself lists.

    python checks/runs-2026-12-27/finding_358.py        (repo root)

Qwen3.5 9B with the statute tools on the 358 scoring questions, three passes; 250 of them have a listed provision
that the question does not name ("unnamed"). Per question the mean over attempts is taken first, then the mean over
questions (as tools/lookup_compare.py does). Measures, in the terms of the search-agent literature:
  hit        an attempt opened at least one unnamed listed provision   (arXiv 2510.24126: ever_read_right_doc)
  coverage   share of the unnamed listed provisions that were opened   (recall)
  precision  share of the opened provisions that the agency lists
  reads      provisions opened per attempt;  look-ups: tool calls per attempt
  right|hit  right answers among attempts with a hit, and among attempts without (descriptive, not causal)
The second block puts the teacher beside the student on the questions both attempted: the teacher (Qwen4 35B-A3B,
one attempt a question, 8 rounds allowed) and each single pass of the student (10 rounds allowed).
The answers are in .pod/ and results/teacher-lookup-full-2026-12-25/ on the machine that ran the sessions; the
output is finding_358.txt beside this script.
"""
import glob, json, random, statistics

L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]  # noqa: E731
R = '.pod/smoke/score/result_%s/unpack%s/out/results/%s-s%d/*.jsonl'
ARMS = [('untuned', 'rulings2', '', 'rerun-lookup_must-untuned'), ('tuned, 96 examples', 'warm4', '', 'warm4-lookup_must-bal96'), ('tuned, 190 examples, training 1', 'warm4', '', 'warm4-lookup_must-bal190'),
        ('tuned, 190 examples, training 2', 'warm5', '', 'warm5-lookup_must-bal190s1'), ('tuned, 190 examples, training 3', 'warm5', '', 'warm5-lookup_must-bal190s2'),
        ('tuned, 343 examples', 'warm4', '', 'warm4-lookup_must-w343'), ('tuned, 420 examples, two teachers', 'warm5', '', 'warm5-lookup_must-big'),
        ('tuned, 402 examples, at most 6 rounds', 'warm[67]', '', 'warm6-lookup_must-open0'), ('tuned, 744 examples, training 1', 'warm[67]', '', 'warm6-lookup_must-full0'),
        ('tuned, 744 examples, training 2', 'warm[67]', '', 'warm6-lookup_must-full1'), ('tuned, 744 examples, training 3', 'warm[67]', '', 'warm6-lookup_must-full2'),
        ('after RL, 12 updates (start: 190, training 1)', 'rlfull', '_out_from10', 'rlfull-lookup_must-u12')]
un = lambda r: [p for p in r.get('listed') or [] if p not in (r.get('named_in_question') or [])]  # noqa: E731
hit = lambda r: float(any(p in r['opened'] for p in un(r)))  # noqa: E731
cov = lambda r: statistics.fmean(float(p in r['opened']) for p in un(r))  # noqa: E731
prec = lambda r: statistics.fmean(float(p in r['listed']) for p in r['opened']) if r['opened'] else None  # noqa: E731
nc = lambda r: len(r['calls']) if isinstance(r.get('calls'), list) else (r.get('calls') or 0)  # noqa: E731


def passes(res, tail, run):
    return [{r['id']: r for r in L(f)} for s in (1, 2, 3) for f in glob.glob(R % (res, tail, run, s))]


print('%-46s hit | coverage | precision | reads | look-ups | right when hit | right when not' % 'on the 250 questions')
for name, res, tail, run in ARMS:
    ps = passes(res, tail, run)
    use = [i for i in ps[0] if un(ps[0][i])]
    per = lambda f: 100 * statistics.fmean(statistics.fmean(f(p[i]) for p in ps) for i in use)  # noqa: E731
    rows = [p[i] for p in ps for i in use]
    pr = [x for x in (prec(r) for r in rows) if x is not None]
    print('%-46s %5.1f%% | %7.1f%% | %8.1f%% | %5.1f | %8.1f | %13.1f%% | %13.1f%%' % (name, per(hit), per(cov), 100 * statistics.fmean(pr), statistics.fmean(len(r['opened']) for r in rows),
          statistics.fmean(nc(r) for r in rows), 100 * statistics.fmean(r['reward'] == 1 for r in rows if hit(r)), 100 * statistics.fmean(r['reward'] == 1 for r in rows if not hit(r))))

T = {r['id']: r for f in glob.glob('results/teacher-lookup-full-2026-12-25/*.jsonl') for r in L(f)}
random.seed(0)
print('\nstudent beside its teacher, on the questions both attempted (teacher: one attempt, 8 rounds allowed; student: 10 rounds allowed)')
print('%-46s n | student hit, each pass | teacher hit | first pass minus teacher | coverage s / t | look-ups s / t | used more than 8 rounds | hit if those count as misses' % '')
for name, res, tail, run in ARMS:
    ps = passes(res, tail, run)
    ids = [i for i in ps[0] if i in T and un(ps[0][i]) and un(T[i])]
    one = [100 * statistics.fmean(hit(p[i]) for i in ids) for p in ps]
    d = sorted(100 * statistics.fmean(hit(ps[0][i]) - hit(T[i]) for i in [random.choice(ids) for _ in ids]) for _ in range(2000))
    rows = [p[i] for p in ps for i in ids]
    print('%-46s %d | %s | %.1f%% | %+.1f [%+.1f, %+.1f] | %.1f%% / %.1f%% | %.1f / %.1f | %.1f%% | %.1f%%' % (
        name, len(ids), ', '.join('%.1f%%' % x for x in one), 100 * statistics.fmean(hit(T[i]) for i in ids), one[0] - 100 * statistics.fmean(hit(T[i]) for i in ids), d[50], d[1949],
        100 * statistics.fmean(cov(r) for r in rows), 100 * statistics.fmean(cov(T[i]) for i in ids), statistics.fmean(nc(r) for r in rows), statistics.fmean(nc(T[i]) for i in ids),
        100 * statistics.fmean((r.get('turns') or 0) > 8 for r in rows), 100 * statistics.fmean(hit(r) if (r.get('turns') or 0) <= 8 else 0.0 for r in rows)))
