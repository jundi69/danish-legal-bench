"""Answer every prompt with a local model, with or without a LoRA adapter from sft.py, in the result format of
tools/run_models.mjs, so tools/score_models.mjs scores local and API models together.

    node tools/run_models.mjs --items items/auto_skat_v4_test_law.jsonl --dump-prompts prompts_v4.jsonl
    python train/generate.py --model Qwen/Qwen3.5-9B --adapter train/runs/qwen3.5-9b-sft-s0/adapter-pass3.safetensors \
        --name qwen3.5-9b-sft-s0 --prompts prompts_v4.jsonl --run v4-s1 --temperature 0.7 --top-p 0.8 --top-k 20 --seed 1

Without --adapter this scores the untuned model, the baseline every trained model is compared with. The prompt is
built by common.prompt_ids, the same function the training sequences start from (thinking switched off).
--temperature 0 (the default) is greedy decoding. One sample per run name; each row records the sampling settings.
Re-running the same command skips prompts already answered. A failed prompt is written with its error.
With sampling, a prompt's sample depends on the batch it lands in, so the seed fixes a run only at the same --batch.

Use a large --batch on a GPU. Measured on one H100 with Qwen3.5 9B (2026-12-22, 48 new tokens, timers on every
layer): about 0.13 s per new token for 1 prompt, 0.14 s for 8 and 0.14 s for 32, so answers per second grow almost
in step with the batch. A step is thousands of small operations started from Python, and the GPU waits between
them. The default of 1 is only the safest for memory.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import git_commit, load, prompt_ids, read_jsonl, sha256  # noqa: E402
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
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--allow-slow", action="store_true", help="run on a GPU without the fast linear-attention kernels")
    a = ap.parse_args(argv)

    out = Path(a.results_dir) / a.run / (a.name.replace("/", "__") + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    earlier = read_jsonl(out) if out.exists() else []
    done = {r["id"] for r in earlier if "error" not in r}
    todo = [p for p in read_jsonl(a.prompts) if p["id"] not in done]

    torch.manual_seed(a.seed)
    tok, model, device = load(a.model, a.allow_slow)
    lora = load_lora(model, a.adapter) if a.adapter else None
    model.eval()
    fixed = {"model": a.name, "run": a.run, "commit": git_commit(), "api": "local-transformers", "cost": None,
             "base_model": a.model, "base_revision": getattr(model.config, "_commit_hash", None),
             "adapter": a.adapter, "adapter_sha256": sha256(a.adapter) if a.adapter else None, "lora": lora,
             "sampling": {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "seed": a.seed,
                          "max_new_tokens": a.max_new_tokens, "batch": a.batch, "thinking": False}}
    # A results file holds one setup: resuming with another adapter or other sampling settings would mix two models.
    if any((r["adapter_sha256"], r["sampling"]) != (fixed["adapter_sha256"], fixed["sampling"]) for r in earlier):
        raise SystemExit(f"{out} was written with another adapter or other sampling settings; use a new --run or --name")
    # <|im_end|> ends a turn; <|endoftext|> (also the padding token) is the checkpoint's other end token.
    stops = sorted({tok.eos_token_id, tok.pad_token_id})
    sample = dict(do_sample=True, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k) if a.temperature > 0 else dict(do_sample=False)

    # Longest prompts first: an out-of-memory failure shows at once, and a batch holds prompts of similar length.
    todo = sorted(((p, prompt_ids(tok, p["system"], p["user"])) for p in todo), key=lambda x: -len(x[1]))
    right = n = 0
    for b in range(0, len(todo), a.batch):
        batch = todo[b:b + a.batch]
        t0 = time.time()
        rows = [{"id": p["id"], "prompt": p["prompt"], "key": p["key"], "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fixed}
                for p, _ in batch]
        try:
            width = max(len(ids) for _, ids in batch)  # pad on the left, so every prompt ends where generation starts
            input_ids = torch.tensor([[tok.pad_token_id] * (width - len(ids)) + ids for _, ids in batch], device=device)
            mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for _, ids in batch], device=device)
            with torch.no_grad():
                gen = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=a.max_new_tokens,
                                     eos_token_id=stops, pad_token_id=tok.pad_token_id, **sample)
            for row, (_, ids), new in zip(rows, batch, gen[:, width:].tolist()):
                end = min((new.index(s) for s in stops if s in new), default=None)
                stopped, new = end is not None, new[:end]
                text = tok.decode(new, skip_special_tokens=True)
                row.update(text=text, answer=parse(text), finish="stop" if stopped else "length",
                           usage={"prompt_tokens": len(ids), "completion_tokens": len(new)})
        except Exception as e:
            for row in rows:
                row.update(error=repr(e)[:500])
        for row in rows:
            row["seconds"] = round((time.time() - t0) / len(rows), 2)
            row["correct"] = (row["answer"] == row["key"]) if row.get("answer") else None
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            right += bool(row["correct"])
            print(f"  {row['id']:<28} {row.get('error', '')[:60] or (row['answer'] or 'unparsed')} (key {row['key']}) {row['seconds']}s", flush=True)
    print(f"{a.name}: {right}/{n} right this session -> {out}")


if __name__ == "__main__":
    main()
