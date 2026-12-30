"""Read the repeat of the verdict-only training by the rule fixed before the run (2026-12-30).   python .pod/smoke/score/repeat_read.py <readout folder>
Headline: the mean of the four new read-outs, each scaled to mean 0 and spread 1 inside a set, minus the untuned model, as ranking (AUC).
Sets are read apart and pooled (mean of the per-set AUCs, weighted by their number of questions). 2,000 redraws of whole rulings, seed 0."""
import json, os, sys
import numpy as np
L = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
S = '.pod/smoke/score/'; D = sys.argv[1].rstrip('/') + '/'; NEW = sys.argv[2].split(',') if len(sys.argv) > 2 else ['vetted-s1', 'pool-s1', 'vetted-s2', 'pool-s2']
src = {r['id']: r['source_eli'] for r in L('items/auto_skat_v5_dyn_sft_train.jsonl') + L(S + 'rulings_items.jsonl')}; key = {}
for f in ('repeat_fresh_prompts', 'verdict_score_prompts', 'verdict_old_prompts'):
    for r in (L(S + f + '.jsonl') if os.path.exists(S + f + '.jsonl') else []): key[r['id']] = r['key'].lower(); src.setdefault(r['id'], r.get('ruling'))
R = {n: {r['id']: r for r in L(D + n + '.jsonl')} for n in ['untuned'] + NEW if os.path.exists(D + n + '.jsonl')}; ids_all = list(R['untuned'])
R = {n: v for n, v in R.items() if set(v) == set(ids_all) or print('NOT WHOLE, left out:', n, len(v))}; NEW = [n for n in NEW if n in R]; print('versions read:', NEW)
SETS = [s for s in ('fresh', 'score', 'old') if any(r['set'] == s for r in R['untuned'].values())]; rng = np.random.default_rng(0); P, B, size = {}, {}, {}
for s in SETS:
    ids = [i for i in ids_all if R['untuned'][i]['set'] == s]; size[s] = len(ids); y = np.array([key[i] == 'ja' for i in ids]); g = np.unique([src[i] for i in ids], return_inverse=True)[1]; k = g.max() + 1
    v = {n: np.array([round(8 * (R[n][i]['lp_ja'] - R[n][i]['lp_nej'])) / 8 for i in ids]) for n in R}  # steps of 1/8, the model's number format, as on 29 December
    z = {n: (x - x.mean()) / x.std() for n, x in v.items()}; m = {**z, 'MEAN': sum(z[n] for n in NEW) / len(NEW)}
    C = {n: (x[y][:, None] > x[~y]) + .5 * (x[y][:, None] == x[~y]) for n, x in m.items()}; W = [np.bincount(rng.integers(0, k, k), minlength=k)[g].astype(float) for _ in range(2000)]
    P[s] = {n: c.mean() for n, c in C.items()}; B[s] = {n: np.array([w[y] @ c @ w[~y] / w[y].sum() / w[~y].sum() for w in W]) for n, c in C.items()}
    print('%-6s %d questions, %d Ja, %d rulings | says Ja: %s' % (s, len(ids), y.sum(), k, {n: round(100 * float((x > 0).mean())) for n, x in v.items()}))
w = {s: size[s] / sum(size.values()) for s in SETS}; P['pooled'] = {n: sum(w[s] * P[s][n] for s in SETS) for n in P[SETS[0]]}; B['pooled'] = {n: sum(w[s] * B[s][n] for s in SETS) for n in P['pooled']}
ok = all(abs(P[k]['untuned'] - t) < .004 for k, t in (('score', .627), ('old', .603))); print('GATE untuned: 358 %.3f (0.627) | 220 %.3f (0.603)  %s' % (P['score']['untuned'], P['old']['untuned'], 'PASS' if ok else 'FAIL'))
if not ok: raise SystemExit('nothing is read: the untuned model does not give its stored figures')
G = {}
for s in ['pooled'] + SETS:
    print('\n== %s | untuned %.3f' % (s, P[s]['untuned']))
    for n in ['MEAN'] + NEW: d = B[s][n] - B[s]['untuned']; G[s, n] = (P[s][n] - P[s]['untuned'], *np.percentile(d, [2.5, 97.5])); print('   %-10s %.3f | minus untuned %+.3f [%+.3f, %+.3f]%s' % (n, P[s][n], *G[s, n], '   <- HEADLINE' if s == 'pooled' and n == 'MEAN' else ''))
if 'fresh' in SETS: a, f = G['pooled', 'MEAN'], G['fresh', 'MEAN']; print('\nBY THE RULE:', 'CONFIRMED, new questions included' if a[1] > 0 and f[1] > 0 else 'REPEATED: pooled range above zero, fresh gain positive but its range is not above zero' if a[1] > 0 and f[0] > 0 else 'NOT CONFIRMED')
