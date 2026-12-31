"""How often does the ruling search find the rulings the council's reasoning cites? No model.

    python tools/rulings_recall.py

Questions: the 58 validation questions, and 300 training questions drawn once (seed 20261225) from those that have at
least one cited ruling the tools may show. Each is searched twice under the time rule: with the question alone, and
with facts and question. Printed per query: the share of the cited, visible rulings among the first 5 hits (what
ruling_search showed until look-up version 3; it shows 10 now) and the first 40, as the mean over questions and pooled over all citations, and how many
questions have none of theirs among the first 40. Questions without a visible cited ruling are left out of the shares.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from danish_tax_rulings.rulings import Rulings, cited_rulings  # noqa: E402

SEED, SAMPLE = 20261225, 300
QUERIES = {'question': lambda q: q['question'], 'facts + question': lambda q: q['context'] + ' ' + q['question']}


def recall(rulings, items):
    """query name -> one (hits in 5, hits in 40, cited) per item"""
    out = {}
    for name, query in QUERIES.items():
        rows = out[name] = []
        for q in items:
            want = set(rulings.listed(q))
            hits = [r['skm'] for r, _ in rulings.search(query(q), q['case_decided'], q['source_eli'], 40)]
            rows.append((len(want & set(hits[:5])), len(want & set(hits)), len(want)))
    return out


def report(label, rulings, items):
    cited = [cited_rulings(q['reasoning']) for q in items]
    use = [q for q in items if rulings.listed(q)]
    held = [sum(k in rulings.by_number for k in c) for c in cited]
    print(f'{label}: {len(items)} questions, {sum(map(bool, cited))} cite a ruling; {sum(map(len, cited))} citations (one per ruling and question), '
          f'{sum(held)} in the collection, {sum(len(rulings.listed(q)) for q in items)} visible under the time rule; {len(use)} questions have a visible one')
    for name, rows in recall(rulings, use).items():
        mean = lambda j: 100 * sum(r[j] / r[2] for r in rows) / len(rows)  # noqa: E731
        pooled = lambda j: 100 * sum(r[j] for r in rows) / sum(r[2] for r in rows)  # noqa: E731
        print(f'  query = {name}: recall at 5 {mean(0):.1f}% (pooled {pooled(0):.1f}%), at 40 {mean(1):.1f}% (pooled {pooled(1):.1f}%); '
              f'none in the first 5: {sum(not r[0] for r in rows)}, none in the first 40: {sum(not r[1] for r in rows)} of {len(rows)}')


def main():
    read = lambda name: [json.loads(l) for l in open(ROOT / 'items' / name, encoding='utf-8') if l.strip()]  # noqa: E731
    rulings = Rulings()
    report('validation', rulings, read('auto_skat_v4_sft_val.jsonl'))
    pool = [q for q in read('auto_skat_v6_sft_train.jsonl') if rulings.listed(q)]
    print(f'training questions with a visible cited ruling: {len(pool)}')
    report('training sample', rulings, random.Random(SEED).sample(pool, SAMPLE))


if __name__ == '__main__':
    main()
