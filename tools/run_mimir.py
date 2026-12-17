"""Answer every item with a Danish Foundation Models Mimir checkpoint on a local GPU, in the same result format as
tools/run_models.mjs, so tools/score_models.mjs scores both together.

Mimir (HRM-Text) needs DFM's patched Transformers (schneiderkamplab/Mimir, patches/transformers.patch); set up by
tools/pod_mimir.sh. Generation follows DFM's documented recipe for Mimir2: the checkpoint's own chat template,
token_type_ids = 1 over the whole prompt so it is read bidirectionally (PrefixLM), SDPA attention, greedy decoding.

    python tools/run_mimir.py --model models/DFM-Mimir-v1.5-Micro --name danish-foundation-models/DFM-Mimir-v1.5-Micro \
        --prompts prompts_p1.jsonl --run v0-2026-12-17 [--max-new-tokens 1024]

prompts_p1.jsonl comes from `node tools/run_models.mjs --dump-prompts prompts_p1.jsonl`.
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse(text):
    # Same rule as run_models.mjs: the last "Svar: Ja/Nej" wins; a bare Ja or Nej as the whole reply also counts.
    m = re.findall(r"svar\s*:\s*\**\s*(ja|nej)\b", text or "", flags=re.I)
    if m:
        return "Ja" if m[-1].lower() == "ja" else "Nej"
    t = re.sub(r'[.!*"]', "", (text or "").strip()).lower()
    return "Ja" if t == "ja" else "Nej" if t == "nej" else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local folder of the downloaded checkpoint")
    ap.add_argument("--name", required=True, help="model id written to the results")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    a = ap.parse_args()

    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, attn_implementation="sdpa", dtype=torch.bfloat16).to("cuda").eval()

    out_dir = Path(a.results_dir) / a.run
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (a.name.replace("/", "__") + ".jsonl")
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l and "error" not in json.loads(l)}
    rows = [json.loads(l) for l in Path(a.prompts).read_text(encoding="utf-8").splitlines() if l]
    right = n = 0
    for p in rows:
        if p["id"] in done:
            continue
        t0 = time.time()
        row = {"id": p["id"], "model": a.name, "run": a.run, "prompt": p["prompt"], "commit": commit,
               "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "key": p["key"], "api": "local-transformers",
               "cost": None}
        try:
            msgs = [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}]
            try:
                inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                                                 enable_thinking=False)
            except Exception:  # a template without a system role: fold the system text into the user turn
                msgs = [{"role": "user", "content": p["system"] + "\n\n" + p["user"]}]
                inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                                                 enable_thinking=False)
                row["system_folded"] = True
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            inputs["token_type_ids"] = torch.ones_like(inputs["input_ids"])
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
            new = gen[0, inputs["input_ids"].shape[1]:]
            text = tok.decode(new, skip_special_tokens=True)
            row.update(text=text, answer=parse(text), usage={"prompt_tokens": int(inputs["input_ids"].shape[1]),
                       "completion_tokens": int(new.shape[0])},
                       finish="length" if new.shape[0] >= a.max_new_tokens else "stop")
        except Exception as e:  # a failed item is logged, not skipped
            row.update(error=repr(e)[:500])
        row["seconds"] = round(time.time() - t0, 2)
        row["correct"] = (row["answer"] == p["key"]) if row.get("answer") else None
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        n += 1
        right += bool(row["correct"])
        print(f"  {p['id']:<24} {row.get('error', '')[:60] or (row['answer'] or 'unparsed')} (key {p['key']}) {row['seconds']}s", flush=True)
    print(f"{a.name}: {right}/{n} right this session -> {out}")


if __name__ == "__main__":
    main()
