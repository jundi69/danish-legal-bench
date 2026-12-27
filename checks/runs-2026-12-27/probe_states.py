"""What does the untuned model hold inside about Ja against Nej, before it writes anything?

    python probe_states.py --model Qwen/Qwen3.5-9B --revision <commit> --prompts probe_prompts.jsonl --out out/probe --seconds 900

Run from the repo root. Each prompt is the scoring prompt of track "rules" (facts and the applied law handed over,
thinking off: common.prompt_ids) followed by the three tokens of "Svar:". One forward pass per prompt, no sampling,
no training, so no seed. Kept per prompt, at a few layers spread over the depth and at the final normed layer:
  view 0  the state at the last prompt token (the model is about to start its answer)
  view 1  the state after the forced "Svar:" (the model is about to write Ja or Nej)
  view 2  the mean state over all prompt tokens
and the log-probabilities of Ja and Nej as the next token at both places. A small classifier is fitted on these
states afterwards, on this PC (probe_fit.py). Prompts go shortest first; one that does not fit in memory is skipped
and counted.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "train")
from common import load, prompt_ids, read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--revision")
ap.add_argument("--prompts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seconds", type=int, default=10 ** 9, help="stop asking after this many seconds and save what is there")
ap.add_argument("--limit", type=int, default=0, help="only the first N prompts (rehearsal)")
ap.add_argument("--allow-slow", action="store_true")
a = ap.parse_args()
T0 = time.time()

tok, model, device = load(a.model, allow_slow=a.allow_slow, revision=a.revision)
model.eval()
ja, nej = tok("Svar: Ja", add_special_tokens=False).input_ids, tok("Svar: Nej", add_special_tokens=False).input_ids
assert len(ja) == len(nej) == 4 and ja[:3] == nej[:3] and ja[3] != nej[3], (ja, nej)
prefix, JA, NEJ = ja[:3], ja[3], nej[3]
OPEN_JA, OPEN_NEJ = tok("Ja", add_special_tokens=False).input_ids[0], tok("Nej", add_special_tokens=False).input_ids[0]
assert OPEN_JA != OPEN_NEJ
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rows = read_jsonl(a.prompts)
if a.limit:
    rows = rows[:a.limit]
# The scoring questions first, so that a time cut costs training questions only; inside each set the shortest first.
todo = sorted(((prompt_ids(tok, p["system"], p["user"]), p) for p in rows), key=lambda x: (x[1]["set"] != "score", len(x[0])))
print(f"PROBE tokenised {len(todo)} prompts in {time.time() - T0:.0f} s; shortest {min(len(x[0]) for x in todo)}, longest {max(len(x[0]) for x in todo)} tokens", flush=True)

# The decoder's layers, for the fallback that reads the states with hooks if the model does not hand them over.
stacks = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and n.split(".")[-1] == "layers" and "vis" not in n]
stack_name, stack = max(stacks, key=lambda x: len(x[1]))
HOW = [None]


def forward(ids):
    """(states per layer incl. the embeddings, final normed states), each [tokens, width], for one prompt."""
    if HOW[0] in (None, "output_hidden_states"):
        o = model.model(input_ids=ids, output_hidden_states=True)
        hs = getattr(o, "hidden_states", None)
        if hs is not None and len(hs) == len(stack) + 1:
            HOW[0] = "output_hidden_states"
            return [h[0] for h in hs], o.last_hidden_state[0]
        assert HOW[0] is None, "the model stopped handing over its states"
        HOW[0] = "hooks"
    got = []
    hooks = [layer.register_forward_hook(lambda m, i, o: got.append((o[0] if isinstance(o, (tuple, list)) else o)[0])) for layer in stack]
    try:
        o = model.model(input_ids=ids)
    finally:
        for h in hooks:
            h.remove()
    assert len(got) == len(stack), (len(got), len(stack))
    return [got[0]] + got, o.last_hidden_state[0]  # no embeddings by this road: the first layer stands in, and is never picked


n_states = len(stack) + 1
# State 0 is the token embeddings: its mean over the prompt is a plain bag of tokens, the control for what the layers add.
PICK = [0] + sorted({round(i * (n_states - 1) / 7) for i in range(1, 8)})  # then seven layers spread over the depth, the last one included
X, meta_rows, skipped, stopped = None, [], [], 0
t_read = time.time()
for k, (base, p) in enumerate(todo):
    if time.time() - T0 > a.seconds:
        stopped = len(todo) - k
        break
    try:
        ids = torch.tensor([base + prefix], device=device)
        with torch.no_grad():
            hs, last = forward(ids)
            assert last.shape[0] == len(base) + len(prefix), (last.shape, len(base))
            end, svar = len(base) - 1, len(base) + len(prefix) - 1
            layers = [hs[i] for i in PICK] + [last]
            v = torch.stack([torch.stack([h[end].float() for h in layers]), torch.stack([h[svar].float() for h in layers]),
                             torch.stack([h[:len(base)].float().mean(0) for h in layers])])  # [3 views, layers, width]
            # The output layer runs on the last four positions only (over every position it would be tens of GB).
            lp = torch.log_softmax(model.lm_head(last[end:]).float(), -1)
            assert lp.shape[0] == len(prefix) + 1, lp.shape
        if X is None:
            X = np.zeros((len(todo),) + tuple(v.shape), np.float16)
            print(f"PROBE states by {HOW[0]}: {n_states} states a prompt (stack {stack_name}, {len(stack)} layers), kept {PICK} and the final normed one; "
                  f"width {v.shape[-1]}; file {X.nbytes / 1e6:.0f} MB", flush=True)
        odd = not bool(torch.isfinite(v).all())  # kept and flagged, not fatal: one odd prompt must not cost the run
        X[len(meta_rows)] = torch.nan_to_num(v, nan=0.0, posinf=6e4, neginf=-6e4).clamp(-6e4, 6e4).cpu().numpy().astype(np.float16)
        meta_rows.append({"id": p["id"], "set": p["set"], "key": p["key"], "prompt_tokens": len(base), "lp_ja": float(lp[-1, JA]), "lp_nej": float(lp[-1, NEJ]),
                          "lp_start": sum(float(lp[j, t]) for j, t in enumerate(prefix)), "lp_open_ja": float(lp[0, OPEN_JA]), "lp_open_nej": float(lp[0, OPEN_NEJ]),
                          "top_open": int(torch.argmax(lp[0])), "max_abs": float(torch.nan_to_num(v).abs().max()), "not_finite": odd})
    except Exception as e:  # out of memory on a long prompt, or anything odd about one prompt; a fault in the code shows on the first prompts and stops the run
        if len(meta_rows) < 5:
            raise
        skipped.append({"id": p["id"], "set": p["set"], "prompt_tokens": len(base), "why": repr(e)[:200]})
        ids = hs = last = None
        if device == "cuda":
            torch.cuda.empty_cache()
    if (k + 1) % 200 == 0:
        print(f"PROBE {k + 1} of {len(todo)} at {time.time() - t_read:.0f} s, {len(base)} tokens, skipped {len(skipped)}", flush=True)

assert meta_rows, "no prompt was read"
np.save(out / "states.npy", X[:len(meta_rows)])
with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
    for r in meta_rows:
        f.write(json.dumps(r) + "\n")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
meta = {"base_model": a.model, "base_revision": getattr(model, "base_revision", None), "script_sha256": sha(__file__), "prompts_sha256": sha(a.prompts),
        "how": HOW[0], "stack": stack_name, "states_a_prompt": n_states, "picked": PICK, "views": ["end of prompt", "after Svar:", "mean over prompt"],
        "shape": list(X[:len(meta_rows)].shape), "prefix_ids": prefix, "ja_id": JA, "nej_id": NEJ, "open_ja_id": OPEN_JA, "open_nej_id": OPEN_NEJ,
        "device": device, "dtype": str(next(model.parameters()).dtype), "torch": torch.__version__, "read": len(meta_rows), "skipped": skipped,
        "not_reached": stopped, "seconds": round(time.time() - T0)}
json.dump(meta, open(out / "meta.json", "w"), indent=1)
print("PROBE_OK", json.dumps({k: meta[k] for k in ("read", "not_reached", "how", "shape", "seconds")}), "skipped", len(skipped), flush=True)
