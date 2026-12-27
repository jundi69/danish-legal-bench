"""Which training questions reinforcement learning may use, which are kept for scoring it, and which it gets when.

    python tools/rl_sets.py --used <earlier training file .jsonl> --out-dir <folder>                                # rl_score_items.jsonl
    python tools/rl_sets.py --used <earlier training file .jsonl> --out-dir <folder> --updates 1 2 --per-answer 16  # and update_1.jsonl, update_2.jsonl

Scoring set: 150 Ja and 150 Nej questions, drawn once from the training questions that no example in --used comes
from, so neither the warm start nor the reinforcement learning has seen them. Every other training question is in the
pool, those in --used included.

An update gets --per-answer Ja and as many Nej questions. Each answer has its own shuffled pile that is dealt from the
top and shuffled again when it runs out, so all questions of an answer come up equally often. Update i is the same for
the same seed, whichever updates were written before it.

The output holds training questions, which are not in git: choose a folder outside it.
"""
import argparse
import json
import random
from pathlib import Path

ITEMS = Path(__file__).resolve().parent.parent / "items"
SCORE_SEED = 20261226
SCORE_PER_ANSWER = 150


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def split(items, used_ids):
    """(scoring questions, pool), both in the order of `items`."""
    rnd = random.Random(SCORE_SEED)
    free = [r for r in items if r["id"] not in used_ids]
    picked = {r["id"] for answer in ("ja", "nej") for r in rnd.sample([r for r in free if r["outcome_class"] == answer], SCORE_PER_ANSWER)}
    return [r for r in items if r["id"] in picked], [r for r in items if r["id"] not in picked]


def questions(pool, update, per_answer=32, seed=0):
    """The questions of update 1, 2, ...: Ja and Nej in turn, none twice in one update."""
    dealt = {}
    for answer in ("ja", "nej"):
        rnd = random.Random(f"{seed}-{answer}")
        own = [r for r in pool if r["outcome_class"] == answer]
        if len(own) < per_answer:
            raise SystemExit(f"{len(own)} {answer} questions in the pool, {per_answer} needed for one update")
        pile = []
        for _ in range(update):
            batch = []
            while len(batch) < per_answer:
                if not pile:  # shuffled again; what this update already holds goes to the bottom
                    fresh, have = rnd.sample(own, len(own)), {r["id"] for r in batch}
                    pile = [r for r in fresh if r["id"] not in have] + [r for r in fresh if r["id"] in have]
                batch.append(pile.pop(0))
        dealt[answer] = batch
    return [r for pair in zip(dealt["ja"], dealt["nej"]) for r in pair]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(ITEMS / "auto_skat_v6_sft_train_shuffled.jsonl"))
    ap.add_argument("--used", required=True, help="training file of the adapter that is the start; one row per example, with its question's id")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--updates", type=int, nargs="*", default=[], help="write the questions of these updates (1 is the first)")
    ap.add_argument("--per-answer", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    items, used = read(a.items), {r["id"] for r in read(a.used)}
    held_out = [p for p in ITEMS.glob("*.jsonl") if "test" in p.name or p.name.endswith("_val.jsonl")]
    wrong = {r["id"] for r in items} & {r["id"] for p in held_out for r in read(p)}
    if wrong or not used <= {r["id"] for r in items}:
        raise SystemExit(f"{len(wrong)} questions are test or validation questions; {len(used - {r['id'] for r in items})} in --used are not training questions: nothing written")
    score, pool = split(items, used)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def write(name, rows):
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
        print(f"{name}: {len(rows)} questions, Ja {sum(r['outcome_class'] == 'ja' for r in rows)}, Nej {sum(r['outcome_class'] == 'nej' for r in rows)}")

    print(f"{len(items)} training questions, {len(used)} used before; none is in the {len(held_out)} test and validation files here")
    write("rl_score_items.jsonl", score)
    print(f"pool: {len(pool)} questions, Ja {sum(r['outcome_class'] == 'ja' for r in pool)}, Nej {sum(r['outcome_class'] == 'nej' for r in pool)}, of them used before {sum(r['id'] in used for r in pool)}")
    for i in a.updates:
        write(f"update_{i}.jsonl", questions(pool, i, a.per_answer, a.seed))


if __name__ == "__main__":
    main()
