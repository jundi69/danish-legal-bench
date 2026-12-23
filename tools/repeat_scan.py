"""How much of a text repeats itself, for model answers and for training targets.

    python tools/repeat_scan.py --answers results/v4-val-c-s1/qwen3.5-9b-sft-c.jsonl [more files] \
        --targets items/auto_skat_v6_sft_train.jsonl --prompts items/auto_skat_v4_sft_val.jsonl \
        --out checks/repeat_scan_sft_c.json

Written after the first tuned model ran four in ten of its answers to the token limit. A position of a text counts
as repeated when the 150 characters that start there already stand at least 150 characters earlier in the same
text (whitespace runs count as one space). The share of repeated positions is near zero for a text that quotes
one passage twice and near one for a text that goes round in a loop.

Per answers file: rows that reached the token limit, and for those rows the share of repeated positions, where the
first repeat starts, and whether the repeated passage stands in the prompt (--prompts: the items the answers
belong to; the question and the facts are searched). Per targets file: the same share for each `reasoning` field,
and with --tokenizer its length in tokens against --limit, the cap on a scored answer.
Read validation answers with this, not test answers: it is a tool for looking at errors.
"""
import argparse
import json
import re
import statistics
from pathlib import Path

SPAN = 150


def read(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def norm(s):
    return re.sub(r"\s+", " ", s or "")


def repeated(text):
    """(share of positions that repeat, start of the first repeat or None)"""
    seen, n, first = {}, 0, None
    for i in range(len(text) - SPAN):
        k = text[i:i + SPAN]
        j = seen.setdefault(k, i)
        if i - j >= SPAN:
            n += 1
            if first is None:
                first = i
    return n / max(1, len(text)), first


def med(xs):
    return round(statistics.median(xs), 3) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", nargs="*", default=[])
    ap.add_argument("--targets", nargs="*", default=[])
    ap.add_argument("--prompts", help="items file of the answered questions")
    ap.add_argument("--tokenizer", help="Hub name of the model whose tokenizer measures the targets")
    ap.add_argument("--limit", type=int, default=4000)
    ap.add_argument("--out")
    a = ap.parse_args()
    shown = {it["id"]: norm(it["question"] + " " + it.get("context", "") + " " + it.get("rules", "")) for it in read(a.prompts)} if a.prompts else {}
    out = {"span_chars": SPAN, "answers": [], "targets": []}
    at_limit = {}
    for path in a.answers:
        rows = read(path)
        cut = [r for r in rows if r.get("finish") == "length"]
        done = [r for r in rows if r.get("finish") != "length"]
        at_limit[path] = {r["id"] for r in cut}
        shares, starts, from_prompt = [], [], 0
        for r in cut:
            t = norm(r["text"])
            share, first = repeated(t)
            shares.append(share)
            if first is not None:
                starts.append(first)
                from_prompt += t[first:first + SPAN] in shown.get(r["id"], "")
        out["answers"].append({
            "file": path, "rows": len(rows), "at_token_limit": len(cut),
            "at_limit_share_repeated_median": med(shares), "at_limit_more_than_half_repeated": sum(s > 0.5 for s in shares),
            "at_limit_first_repeat_char_median": med(starts), "at_limit_repeat_found_in_prompt": from_prompt,
            "finished_share_repeated_median": med([repeated(norm(r["text"]))[0] for r in done]),
            "finished_tokens_median": med([r["usage"]["completion_tokens"] for r in done]),
            "finished_tokens_max": max([r["usage"]["completion_tokens"] for r in done], default=None)})
    if len(at_limit) > 1:
        sets = list(at_limit.values())
        out["at_limit_in_every_file"] = len(set.intersection(*sets))
        out["at_limit_in_any_file"] = len(set.union(*sets))
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    for path in a.targets:
        items = read(path)
        shares = [repeated(norm(it["reasoning"]))[0] for it in items]
        some = [s for s in shares if s > 0]
        row = {"file": path, "rows": len(shares), "with_a_repeated_passage": len(some),
               "share_repeated_median_of_those": med(some), "share_repeated_max": round(max(shares), 3)}
        if tok:
            n = sorted(len(tok(it["reasoning"], add_special_tokens=False).input_ids) for it in items)
            row.update(tokenizer=a.tokenizer, tokens_median=n[len(n) // 2], tokens_max=n[-1],
                       longer_than_limit=sum(x > a.limit for x in n), limit=a.limit)
        out["targets"].append(row)
    text = json.dumps(out, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
