"""Did the RL run have anything to learn from? Per update: the share of questions whose eight attempts all earned the
same right/wrong reward (such a question pushes the model nowhere), and how the attempts leaned.

    python checks/runs-2026-12-27/rl_groups.py        (repo root)

The attempts are in .pod/ on the machine that ran the session and are not in the repository; the output is
rl_groups.txt beside this script. The count follows a research note on GRPO for tool calling
(https://yashdthapliyal.com/blog/ministral-toolrl.html), where 78% of the groups had identical rewards.
"""
import collections, glob, json, statistics

print('update | questions | Ja keys | all 8 attempts same reward | all right | all wrong | right | says Ja | no answer')
for u in range(1, 13):
    rows = [json.loads(l) for l in open(glob.glob('.pod/smoke/score/result_rlfull/unpack_out_from*/out/rl/full/update_%d/attempts.jsonl' % u)[0], encoding='utf-8') if l.strip()]
    g = collections.defaultdict(list)
    for r in rows:
        g[r['id']].append(r)
    share = lambda f: 100 * statistics.fmean(f(v) for v in g.values())  # noqa: E731
    ja = [(x['key'] if x['reward'] == 1 else ('nej' if x['key'] == 'ja' else 'ja')) == 'ja' for x in rows if x['answered']]
    print('%6d | %9d | %7d | %25.0f%% | %8.0f%% | %8.0f%% | %4.0f%% | %6.0f%% | %8.0f%%' % (
        u, len(g), sum(v[0]['key'] == 'ja' for v in g.values()), share(lambda v: len({x['reward'] for x in v}) == 1), share(lambda v: all(x['reward'] == 1 for x in v)),
        share(lambda v: all(x['reward'] == 0 for x in v)), 100 * statistics.fmean(x['reward'] == 1 for x in rows), 100 * statistics.fmean(ja), 100 * statistics.fmean(not x['answered'] for x in rows)))
