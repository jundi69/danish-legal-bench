"""How likely does a model find Ja against Nej, read from its scores and not from sampled answers?

    python readout.py --model Qwen/Qwen3.5-9B --revision <commit> [--adapter adapter.safetensors] \
        --prompts val=prompts_val.jsonl old=prompts_dyn.jsonl --out out/readout

Run from the repo root. Each prompt is the scoring prompt (common.prompt_ids) followed by the three tokens of
"Svar:". One forward pass gives the log-probability of " Ja" and of " Nej" as the next token, from the full
distribution. The answer-only model was trained to write exactly "Svar: Ja" or "Svar: Nej" after the prompt, so this
is its own answer without the luck of sampling. For the untuned model it is the answer it would give if it had to
answer at once, without writing its reasoning first.

The base model is read first; with --adapter the adapter is then added to the same loaded model (wrapped, as
trained) and the prompts are read again. No sampling, so no seed.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "train")
from common import git_commit, load, prompt_ids, read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--revision")
ap.add_argument("--adapter")
ap.add_argument("--prompts", nargs="+", required=True, help="name=file pairs")
ap.add_argument("--out", required=True)
ap.add_argument("--allow-slow", action="store_true")
ap.add_argument("--skip-base", action="store_true", help="with --adapter: do not read the untuned model again")
ap.add_argument("--name", default="answer-only", help="name of the adapter's output file")
a = ap.parse_args()

tok, model, device = load(a.model, allow_slow=a.allow_slow, revision=a.revision)
model.eval()
ja, nej = tok("Svar: Ja", add_special_tokens=False).input_ids, tok("Svar: Nej", add_special_tokens=False).input_ids
assert len(ja) == len(nej) == 4 and ja[:3] == nej[:3] and ja[3] != nej[3], (ja, nej)
prefix, JA, NEJ = ja[:3], ja[3], nej[3]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
sets = [(s.split("=", 1)[0], read_jsonl(s.split("=", 1)[1])) for s in a.prompts]


def read(name):
    t0, n = time.time(), 0
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for set_name, rows in sets:
            for p in rows:
                base = prompt_ids(tok, p["system"], p["user"])
                ids = torch.tensor([base + prefix], device=device)
                with torch.no_grad():
                    # The output layer runs on the last four positions only. Over every position it would be
                    # prompt length x vocabulary numbers, tens of GB for a long prompt (as sft.py notes too).
                    # A PrefixLM model (Mimir) reads the prompt in both directions and its own answer left to right.
                    kinds = {"token_type_ids": torch.tensor([[1] * len(base) + [0] * len(prefix)], device=device)} if getattr(model.config, "prefix_lm", False) else {}
                    h = model.model(input_ids=ids, **kinds).last_hidden_state[0, len(base) - 1:]
                    lp = torch.log_softmax(model.lm_head(h).float(), -1)
                assert lp.shape[0] == len(prefix) + 1, lp.shape
                last = lp[-1]
                # How natural the forced start is for this model: log-probability of writing "Svar:" right away.
                start = sum(float(lp[k, t]) for k, t in enumerate(prefix))
                top = int(torch.argmax(last))
                first = torch.topk(lp[0], 5)  # what it would write first if nothing were forced (compared with vLLM)
                one_way = {}
                if kinds:  # the same five tokens when the prompt is read left to right only, the mistake vllm_parity.py looks for
                    with torch.no_grad():
                        w = model.lm_head(model.model(input_ids=ids[:, :len(base)]).last_hidden_state[0, -1:]).float()
                    one_way = {"one_way": torch.log_softmax(w, -1)[0, first.indices].tolist()}
                f.write(json.dumps({"id": p["id"], "set": set_name, "model": name, "key": p["key"], "lp_ja": float(last[JA]),
                                    "lp_nej": float(last[NEJ]), "lp_start": start, "top_id": top, "top_lp": float(last[top]),
                                    "prompt_tokens": len(base),
                                    "first_top": [[int(i), float(v)] for v, i in zip(*first)], **one_way}) + "\n")
                n += 1
    print(f"READ {name}: {n} prompts in {time.time() - t0:.0f} s", flush=True)


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
meta = {"base_model": a.model, "base_revision": getattr(model, "base_revision", None), "commit": git_commit(),
        "script_sha256": sha(__file__), "prefix_ids": prefix, "ja_id": JA, "nej_id": NEJ, "device": device,
        "dtype": str(next(model.parameters()).dtype), "sets": {n: len(r) for n, r in sets}, "torch": torch.__version__}
if not (a.skip_base and a.adapter):
    read("untuned")
if a.adapter:
    from lora import load_lora
    meta["adapter_sha256"] = sha(a.adapter)
    meta["lora"] = load_lora(model, a.adapter)
    model.to(device).eval()
    read(a.name)
json.dump(meta, open(out / "meta.json", "w"), indent=1)
print("READOUT_OK", json.dumps({k: meta[k] for k in ("base_revision", "commit", "sets")}))
