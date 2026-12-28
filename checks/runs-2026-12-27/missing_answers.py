"""Why the untuned model gives no answer in 16% of its attempts with the statute tools, and which way the attempts that
the RL update left out would have been pushed.

    python checks/runs-2026-12-27/missing_answers.py        (repo root; the attempts are in .pod/, not in the repository)

"Mostly repeated": at least half of the text's sentences (over 20 characters) have already stood in it.
"""
import collections, glob, json, re, statistics, sys
sys.path.insert(0, 'train')
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]  # noqa: E731
rows = [r for s in (1, 2, 3) for f in glob.glob('.pod/smoke/score/result_rulings2/unpack/out/results/rerun-lookup_must-untuned-s%d/*.jsonl' % s) for r in L(f)]
miss = [r for r in rows if not r['answered']]; cut = [r for r in miss if r['finish'] == 'length']
def repeated(t):
    s = [x.strip() for x in re.split(r'(?<=[.!?:])\s+|\n', t) if len(x.strip()) > 20]
    return 1 - len(set(s)) / len(s) if s else 0
print('untuned, statute tools: %d attempts, %d without an answer, %d of them cut at the token limit, %d of those mostly repeated sentences' % (len(rows), len(miss), len(cut), sum(repeated(r['reply']) >= 0.5 for r in cut)))
def aim(r):  # as in train/rl.py
    o, l = {tuple(p) for p in r['opened']}, {tuple(p) for p in r['listed']}
    return 2 * len(o & l) / (len(o) + len(l)) if o & l else 0.0
files = {int(re.search(r'update_(\d+)', f)[1]): f for f in glob.glob('.pod/smoke/score/result_rlfull/unpack*/out/rl/full/update_*/attempts.jsonl')}
up = down = 0
print('attempts at the round limit, by their reward against the mean of their question: update | above | below | equal')
for u in sorted(files):
    g = collections.defaultdict(list)
    for r in L(files[u]): g[r['id']].append((float(r['reward'] >= 1) + 0.5 * aim(r), r['forced']))
    d = [x - statistics.fmean(y for y, _ in v) for v in g.values() for x, forced in v if forced]
    a, b = sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d); up += a; down += b
    print('%6d | %4d | %4d | %4d' % (u, a, b, len(d) - a - b))
print('all twelve: above %d, below %d' % (up, down))
