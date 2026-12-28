"""How often attempts of the RL run ran into the round limit, and how much of the training signal was dropped with them.

    python checks/runs-2026-12-27/rl_limit.py        (repo root; the attempts are in .pod/, not in the repository)

train/rl.py leaves an attempt that answered in the last call, with tools off, out of the update: the chat template
writes such an exchange differently from what the model saw. It still counts in its question's mean reward.
"""
import glob, json, re
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]  # noqa: E731
files = {int(re.search(r'update_(\d+)', f)[1]): f for f in glob.glob('.pod/smoke/score/result_rlfull/unpack*/out/rl/full/update_*/attempts.jsonl')}
print('update | attempts | hit the round limit | share of the advantage left out, all reasons | tool calls that failed | right')
for u in sorted(files):
    rows = L(files[u]); batch = next(x for x in L(files[u].replace('attempts', 'log')) if x['event'] == 'batch')
    calls = [c for r in rows for c in r['calls']]
    print('%6d | %8d | %19d | %42.1f%% | %21.1f%% | %4.1f%%' % (u, len(rows), sum(r['forced'] for r in rows), 100 * batch['share_of_advantage_skipped'],
          100 * sum(c['failed'] for c in calls) / len(calls), 100 * sum(r['reward'] == 1 for r in rows) / len(rows)))
print('\nscoring, 358 questions, three passes: attempts that hit the limit | tool calls that failed')
for name, run in (('start adapter', 'start'), ('after 12 updates', 'u12')):
    rows = [r for s in (1, 2, 3) for f in glob.glob('.pod/smoke/score/result_rlfull/unpack_out_from10/out/results/rlfull-lookup_must-%s-s%d/*.jsonl' % (run, s)) for r in L(f)]
    calls = [c for r in rows for c in r['calls']]
    print('%-18s %5.1f%% | %4.1f%%' % (name, 100 * sum(r['forced'] for r in rows) / len(rows), 100 * sum(c['failed'] for c in calls) / len(calls)))
