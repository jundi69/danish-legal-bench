"""Do the served models start their answers as Transformers says they should? Stored data only, no GPU.
For each question the read-out holds the five likeliest first tokens (Transformers). Under settings C (temperature 0.7, top-p 0.8)
each has a known chance of being drawn. Expected against observed count of the likeliest one, over 358 questions x 3 passes; and
the same with the read-outs dealt to the wrong questions, to show what a mismatch would look like."""
import json, sys, random
import numpy as np
from transformers import AutoTokenizer
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]; O = sys.argv[1].rstrip('/') + '/'
def drawn(top):
    p = np.exp(np.array([v for _, v in top]) / .7); lp = p / p.sum(); keep = np.cumsum(lp) - lp < .8; q = lp * keep; return q / q.sum()
for repo, rev, name, run in (('danish-foundation-models/munin-apertus-8b', '52a0820be2e8dc11a746644046f64834c67d666d', 'munin-apertus-8b', 'danish'), ('danish-foundation-models/munin-ministral3-8B', 'd7f8d5308dc2cf3a1f3585140fde90a90b372676', 'munin-ministral3-8B', 'danish'),
                             ('danish-foundation-models/munin-qwen3.5-9B', '6473722de94e3dda8eb99a3aeb57a5d2a5a2112c', 'munin-qwen3.5-9B', 'danish'), ('Qwen/Qwen3.5-9B', 'c202236235762e1c871ad0ccb60c8ee5ba337b9a', 'qwen3.5-9b', 'cause-base')):
    t = AutoTokenizer.from_pretrained(repo, revision=rev); T = {r['id']: r['first_top'] for r in L(O + 'readout/%s/untuned.jsonl' % name) if r['set'] == 'base'}
    first = [(r['id'], (t(r['text'], add_special_tokens=False).input_ids or [None])[0]) for s in (1, 2, 3) for r in L(O + 'results/%s-s%d/%s.jsonl' % (run, s, name))]
    ids = list(T); sh = ids[:]; random.Random(0).shuffle(sh); W = dict(zip(ids, sh))
    e = np.array([drawn(T[i])[0] for i, _ in first]); o = np.array([f == T[i][0][0] for i, f in first]); bad = np.array([f == T[W[i]][0][0] for i, f in first]); five = np.mean([f in [k for k, _ in T[i]] for i, f in first])
    print('%-20s likeliest first token: expected %.1f%%, observed %.1f%% (spread by luck %.1f) | with the read-outs shuffled %.1f%% | first token among the five %.1f%% | "%s"' % (name, 100 * e.mean(), 100 * o.mean(), 100 * np.sqrt((e * (1 - e)).sum()) / len(e), 100 * bad.mean(), 100 * five, '", "'.join(sorted({t.decode([T[i][0][0]]) for i in ids})[:6]).replace('\n', '\\n')))
