"""Compare look-up runs on the same questions: each run's measures, or the paired difference between two runs.

    python tools/lookup_compare.py <folder A> <run name A> [<folder B> <run name B>]

A run name is the part before "-s<N>", for example "warm1-val-lookup_must"; samples 1 to 3 are read. With one run:
its procedure measures. With two (A = the model after the warm start, B = untuned): the paired difference A minus B
per measure, with a range from 2,000 resamples of whole decisions (seed 12345).

Per question, each measure is the mean over the samples:
  answered      the reply has an answer line
  own stop      the model stopped by itself: not the forced last call and not cut at the token limit
  opened        a provision the council lists was opened in full (questions with a listed provision only)
  cited recall, cited precision   as scored when the attempt ran (questions with a listed provision only)
  right         the answer line is the council's
  said Ja       the answer line says Ja (of all attempts; added 2026-12-24 after stage 1, before any tuned model was
                scored: the kept examples were 15 Ja to 4 Nej, and validation is half Ja, so a model that drifts to Ja
                and always answers reaches 50% right without knowing more)
"""
import json
import random
import sys
from pathlib import Path

MEASURES = ('answered', 'own stop', 'opened', 'cited recall', 'cited precision', 'right', 'said Ja')


def load(folder, name):
    out = {}
    for n in (1, 2, 3):
        files = list((Path(folder) / f'{name}-s{n}').glob('*.jsonl'))
        for r in map(json.loads, open(files[0], encoding='utf-8')) if files else ():
            out.setdefault(r['id'], []).append(r)
    return out


def measures(rows):
    """One question's samples -> its value per measure (None where the measure does not apply)."""
    has_list = bool(rows[0]['listed'])
    mean = lambda f: sum(f(r) for r in rows) / len(rows)  # noqa: E731
    return {'answered': mean(lambda r: r['answered']),
            'own stop': mean(lambda r: float(not r['forced'] and r.get('finish') != 'length' and not r.get('error'))),
            'opened': mean(lambda r: float(any(p in r['opened'] for p in r['listed']))) if has_list else None,
            'cited recall': mean(lambda r: r.get('cited_recall', 0.0)) if has_list else None,
            'cited precision': mean(lambda r: r.get('cited_precision', 0.0)) if has_list else None,
            'right': mean(lambda r: r['reward']),
            'said Ja': mean(lambda r: float(bool(r['answered']) and (r['reward'] == 1) == (r['key'] == 'ja')))}


def spread(values_by_decision):
    rnd, keys, out = random.Random(12345), sorted(values_by_decision), []
    for _ in range(2000):
        d = [v for k in rnd.choices(keys, k=len(keys)) for v in values_by_decision[k]]
        out.append(100 * sum(d) / len(d))
    out.sort()
    return out[50], out[1949]


def report(a, b=None):
    ids = sorted(set(a) & set(b)) if b else sorted(a)
    ma, mb = {i: measures(a[i]) for i in ids}, {i: measures(b[i]) for i in ids} if b else None
    for m in MEASURES:
        use = [i for i in ids if ma[i][m] is not None]
        by = {}
        for i in use:
            by.setdefault(i.rsplit('-', 1)[0], []).append(ma[i][m] - mb[i][m] if b else ma[i][m])
        lo, hi = spread(by)
        va = 100 * sum(ma[i][m] for i in use) / len(use)
        if b:
            vb = 100 * sum(mb[i][m] for i in use) / len(use)
            print(f'{m:16} A {va:5.1f}%  B {vb:5.1f}%  A minus B {va - vb:+5.1f} points [{lo:+.1f}, {hi:+.1f}]  ({len(use)} questions, {len(by)} decisions)')
        else:
            print(f'{m:16} {va:5.1f}% [{lo:.1f}, {hi:.1f}]  ({len(use)} questions, {len(by)} decisions)')


if len(sys.argv) not in (3, 5):
    raise SystemExit(__doc__)
a = load(sys.argv[1], sys.argv[2])
rows = [r for rs in a.values() for r in rs]
print(f"A = {sys.argv[2]}: {len(a)} questions, {len(rows)} attempts, loop version {sorted({r.get('lookup_version', 1) for r in rows})}, "
      f"why replies ended {'recorded' if any('finish' in r for r in rows) else 'not recorded (a cut-off reply counts as an own stop here)'}")
if len(sys.argv) > 4:
    b = load(sys.argv[3], sys.argv[4])
    print(f'B = {sys.argv[4]}: {len(b)} questions, {sum(len(v) for v in b.values())} attempts')
    report(a, b)
else:
    report(a)
