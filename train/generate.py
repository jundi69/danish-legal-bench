"""Answer every prompt with a local model, with or without a LoRA adapter from sft.py, in the result format of
tools/run_models.mjs, so tools/score_models.mjs scores local and API models together.

    node tools/run_models.mjs --items items/auto_skat_v4_test_law.jsonl --dump-prompts prompts_v4.jsonl
    python train/generate.py --model Qwen/Qwen3.5-9B --adapter train/runs/qwen3.5-9b-sft-s0/adapter-pass3.safetensors \
        --name qwen3.5-9b-sft-s0 --prompts prompts_v4.jsonl --run v4-s1 --temperature 0.7 --top-p 0.8 --top-k 20 --seed 1

Without --adapter this scores the untuned model, the baseline every trained model is compared with. The prompt is
built by common.prompt_ids, the same function the training sequences start from (thinking switched off).
--temperature 0 (the default) is greedy decoding. One sample per run name; each row records the sampling settings.
Re-running the same command skips prompts already answered. A failed prompt is written with its error.
With sampling, a prompt's sample depends on the batch it lands in, so the seed fixes a run only at the same --batch,
--batch-tokens and --round-tokens.

Use large batches on a GPU. Measured on one H100 with Qwen3.5 9B (2026-12-22, 48 new tokens, timers on every
layer): about 0.13 s per new token for 1 prompt, 0.14 s for 8 and 0.14 s for 32, so answers per second grow almost
in step with the batch. A step is thousands of small operations started from Python, and the GPU waits between
them. The default of 1 is only the safest for memory.

Two settings keep large batches cheap:

--batch-tokens caps a batch by its size in tokens (prompts padded to the longest, plus the new tokens of the round),
so short prompts go many to a batch and long ones few. --batch still caps the number of prompts and defaults to 1,
so set it high as well. Memory follows the size in tokens, not the number of prompts: on an 80 GB H100, 24 prompts
padded to 12,451 tokens peaked at 68 GiB and 32 of them did not fit (2026-12-22). One prompt over the cap still runs.

--round-tokens generates in rounds. A batch lasts until its longest answer ends, and long answers are common: of 58
untuned answers to the validation questions, 16 ran past 512 tokens and 4 were still going at the cap of 1,200,
so all 3 batches ran the full 1,200 steps (2026-12-22). After each round the finished answers are written, and the unfinished ones continue from the
tokens they already have, regrouped into fewer batches. An answer is still one left-to-right sample from the
model; its earlier tokens are read again as part of the prompt instead of being kept in the cache.

The tokens of answers still under way are kept in <results file>.partial.jsonl, and a re-run continues them. Without
that, a re-run after an interruption would draw the long answers again and keep the short ones, which favours short
answers.

With --endpoint the answers come from a serving engine (vLLM) that has the model loaded, and none of the batching
above applies: the engine batches by itself and takes a new request the moment another finishes.

    vllm serve <model folder> --served-model-name model --host 127.0.0.1 --port 8000 --language-model-only --max-model-len 20000
    python train/generate.py --endpoint http://127.0.0.1:8000/v1 --model <the same folder> --name ... --prompts ... --run ... \
        --temperature 0.7 --top-p 0.8 --top-k 20 --seed 1 --max-new-tokens 4000 --batch 128

The prompt is sent as the token ids of common.prompt_ids, not as chat messages, so the engine sees the prompt the
model was trained on, and the row is refused if the engine counts another number of prompt tokens. --batch is the
number of requests in flight. Every request carries the run's seed. A tuned model is served from a folder written
by merge.py; its merged.json says which base model and adapter the folder holds, and the rows repeat that.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import git_commit, load, prompt_ids, read_jsonl, sha256, snapshot  # noqa: E402
from lora import load_lora  # noqa: E402


def parse(text):
    # Same rule as tools/run_models.mjs: the last "Svar: Ja/Nej" wins; a bare Ja or Nej as the whole reply also counts.
    m = re.findall(r"svar\**\s*:\s*\**\s*(ja|nej)\b", text or "", flags=re.I)
    if m:
        return "Ja" if m[-1].lower() == "ja" else "Nej"
    t = re.sub(r'[.!*"]', "", (text or "").strip()).lower()
    return "Ja" if t == "ja" else "Nej" if t == "nej" else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--name", required=True, help="model id written to the results")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--max-new-tokens", type=int, default=16000, help="the same cap as run_models.mjs")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1, help="most prompts in one batch")
    ap.add_argument("--batch-tokens", type=int, default=0, help="most tokens in one batch, padding and the round's new tokens included; 0 = no limit")
    ap.add_argument("--round-tokens", type=int, default=0, help="new tokens per round before unfinished answers are regrouped; 0 = one round")
    ap.add_argument("--allow-slow", action="store_true", help="run on a GPU without the fast linear-attention kernels")
    ap.add_argument("--revision", help="commit of --model on the Hub; the commit that was loaded is recorded either way")
    ap.add_argument("--endpoint", help="base URL of a vLLM server that serves --model, such as http://127.0.0.1:8000/v1")
    ap.add_argument("--served-name", default="model", help="the name the server gives the model")
    ap.add_argument("--presence-penalty", type=float, default=0.0, help="with --endpoint only; the frozen setting is 0")
    a = ap.parse_args(argv)
    if a.batch < 1:
        ap.error("--batch must be at least 1")
    if a.endpoint and (a.adapter or a.batch_tokens or a.round_tokens):
        ap.error("--endpoint takes no --adapter (serve a folder from merge.py), --batch-tokens or --round-tokens")
    if a.presence_penalty and not a.endpoint:
        ap.error("--presence-penalty needs --endpoint: transformers' generate has no such setting")

    out = Path(a.results_dir) / a.run / (a.name.replace("/", "__") + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    earlier = read_jsonl(out) if out.exists() else []
    done = {r["id"] for r in earlier if "error" not in r}
    todo = [p for p in read_jsonl(a.prompts) if p["id"] not in done]

    torch.manual_seed(a.seed)
    sampling = {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "seed": a.seed,
                "max_new_tokens": a.max_new_tokens, "batch": a.batch, "batch_tokens": a.batch_tokens,
                "round_tokens": a.round_tokens, "thinking": False}
    if a.endpoint:
        from transformers import AutoTokenizer
        folder, commit = snapshot(a.model, a.revision)
        tok = AutoTokenizer.from_pretrained(folder)
        merged = Path(folder) / "merged.json"
        origin = json.loads(merged.read_text(encoding="utf-8")) if merged.exists() else {
            "base_model": a.model, "base_revision": commit, "adapter": None, "adapter_sha256": None, "lora": None}
        api = "vllm " + json.load(urlopen(a.endpoint.rsplit("/v1", 1)[0] + "/version", timeout=60))["version"]
        sampling["presence_penalty"] = a.presence_penalty
    else:
        tok, model, device = load(a.model, a.allow_slow, a.revision)
        lora = load_lora(model, a.adapter) if a.adapter else None
        model.eval()
        origin = {"base_model": a.model, "base_revision": model.base_revision, "adapter": a.adapter,
                  "adapter_sha256": sha256(a.adapter) if a.adapter else None, "lora": lora}
        api = "local-transformers"
    fixed = {"model": a.name, "run": a.run, "commit": git_commit(), "api": api, "cost": None, **origin, "sampling": sampling}
    # A results file holds one setup: resuming with another adapter or other sampling settings would mix two models.
    # Files written before --batch-tokens and --round-tokens existed were made with neither.
    setup = [fixed["adapter_sha256"], fixed["sampling"]]
    if any([r["adapter_sha256"], {"batch_tokens": 0, "round_tokens": 0, **r["sampling"]}] != setup for r in earlier):
        raise SystemExit(f"{out} was written with another adapter or other sampling settings; use a new --run or --name")
    # <|im_end|> ends a turn; <|endoftext|> (also the padding token) is the checkpoint's other end token.
    stops = sorted({tok.eos_token_id, tok.pad_token_id})
    sample = dict(do_sample=True, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k) if a.temperature > 0 else dict(do_sample=False)

    # Each prompt carries the tokens generated for it so far; a later round, or a re-run, continues from them.
    partial = out.with_name(out.name + ".partial.jsonl")
    saved = {r["id"]: r for r in (read_jsonl(partial) if partial.exists() else []) if r["setup"] == setup}  # the last line of an id wins
    work = [{"p": p, "ids": prompt_ids(tok, p["system"], p["user"]), "new": saved.get(p["id"], {}).get("new", []),
             "seconds": saved.get(p["id"], {}).get("seconds", 0.0)} for p in todo]
    right = n = failed = 0

    def write(w, **result):
        nonlocal right, n, failed
        p = w["p"]
        row = {"id": p["id"], "prompt": p["prompt"], "key": p["key"], "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               **fixed, **result, "seconds": round(w["seconds"], 2)}
        row["correct"] = (row["answer"] == row["key"]) if row.get("answer") else None
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        n += 1
        right += bool(row["correct"])
        failed += "error" in row
        print(f"  {row['id']:<28} {row.get('error', '')[:60] or (row['answer'] or 'unparsed')} (key {row['key']}) {row['seconds']}s", flush=True)

    def ask(w):
        """One prompt through the server: (result fields, seconds the request took, waiting in the server's queue included)."""
        t0 = time.time()
        body = {"model": a.served_name, "prompt": w["ids"], "max_tokens": a.max_new_tokens, "temperature": a.temperature,
                "top_p": a.top_p, "seed": a.seed, "presence_penalty": a.presence_penalty, "stop_token_ids": stops}
        if a.top_k:
            body["top_k"] = a.top_k
        try:
            req = Request(a.endpoint + "/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            r = json.load(urlopen(req, timeout=4 * 3600))
            c, u = r["choices"][0], r["usage"]
            if u["prompt_tokens"] != len(w["ids"]):
                raise ValueError(f"the server counted {u['prompt_tokens']} prompt tokens, the prompt has {len(w['ids'])}")
            result = {"text": c["text"], "answer": parse(c["text"]), "finish": "length" if c["finish_reason"] == "length" else "stop",
                      "usage": {"prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"]}}
        except Exception as e:
            result = {"error": repr(e)[:500]}
        return result, time.time() - t0

    if a.endpoint:
        with ThreadPoolExecutor(a.batch) as pool:
            asked = {pool.submit(ask, w): w for w in work}
            for f in as_completed(asked):  # rows are written here, one at a time, in the order the answers arrive
                result, asked[f]["seconds"] = f.result()
                write(asked[f], **result)
        work = []

    while work:
        # No answer may pass the cap. Within one run every unfinished answer has the same number of new tokens; after a
        # re-run they can differ, and the round is then as long as the answer nearest the cap allows.
        step = min(a.round_tokens or a.max_new_tokens, a.max_new_tokens - max(len(w["new"]) for w in work))
        # Longest first, so a batch holds sequences of similar length.
        work.sort(key=lambda w: -len(w["ids"]) - len(w["new"]))
        unfinished = []
        while work:
            width = len(work[0]["ids"]) + len(work[0]["new"])
            size = min(a.batch, max(1, a.batch_tokens // (width + step))) if a.batch_tokens else a.batch
            batch, work = work[:size], work[size:]
            t0 = time.time()
            try:
                seqs = [w["ids"] + w["new"] for w in batch]
                # pad on the left, so every sequence ends where generation starts
                input_ids = torch.tensor([[tok.pad_token_id] * (width - len(x)) + x for x in seqs], device=device)
                mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in seqs], device=device)
                with torch.no_grad():
                    gen = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=step,
                                         eos_token_id=stops, pad_token_id=tok.pad_token_id, **sample)
                news, error = gen[:, width:].tolist(), None
            except Exception as e:
                news, error = [None] * len(batch), repr(e)[:500]
            for w, new in zip(batch, news):
                w["seconds"] += (time.time() - t0) / len(batch)
                if error:
                    write(w, error=error)
                    continue
                end = min((new.index(x) for x in stops if x in new), default=None)
                w["new"] += new[:end]
                if end is None and len(w["new"]) < a.max_new_tokens:
                    unfinished.append(w)
                    with partial.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"id": w["p"]["id"], "new": w["new"], "seconds": w["seconds"], "setup": setup}) + "\n")
                    continue
                text = tok.decode(w["new"], skip_special_tokens=True)
                write(w, text=text, answer=parse(text), finish="stop" if end is not None else "length",
                      usage={"prompt_tokens": len(w["ids"]), "completion_tokens": len(w["new"])})
        work = unfinished
    if not failed:  # a failed prompt is tried again by a re-run, from the tokens it has
        partial.unlink(missing_ok=True)
    print(f"{a.name}: {right}/{n} right this session -> {out}")


if __name__ == "__main__":
    main()
