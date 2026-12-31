"""Supervised fine-tuning with LoRA: teach a small model to write the agency's reasoning and end with its answer.

    python train/sft.py --model Qwen/Qwen3.5-9B --train train/skat-sft-v4/train.jsonl \
        --val train/skat-sft-v4/validation.jsonl --out train/runs/qwen3.5-9b-sft-s0 --seed 0
    python train/sft.py --model Qwen/Qwen3.5-9B --train ... --val ... --dry     # token counts only, no model loaded

Each row (tools/export_sft_dataset.mjs) holds the exact scoring prompt and the target text. A training sequence is
the prompt as the scoring script builds it (common.prompt_ids), then the target, then the end-of-turn token. The
loss is the cross-entropy on the target and end tokens only, averaged per row, so every row weighs the same.

Fixed before any run, not chosen from validation or test scores: 3 passes over the data (ported from "Quagmires
in SFT-RL post-training", arXiv 2510.01624, which warns against picking the stopping point from held-out scores),
rank 32, alpha 32, learning rate 1e-4 with 20 warm-up steps (about 10 times a full fine-tuning rate, after
"LoRA Without Regret"). The validation loss is logged after each pass and decides nothing.

A row longer than --max-tokens is left out and counted, never cut: a cut row would lose its answer line.

--weight-answers is for a training file with more Ja rows than Nej rows (the source is two-thirds Ja). Each row's
gradient is then scaled by rows / (2 * rows with the same answer), so the Ja rows together and the Nej rows
together pull equally and the average weight stays 1. Every row is still trained on; the alternative used for the
first training file was to drop Ja rows until the counts matched. The weight covers the whole target, reasoning
included, not only the answer line. The logged losses stay unweighted, so runs with and without it compare.
--answer-only trains on the answer line alone. It is the control for the reasoning: two studies found a model
trained on labels only level with, or ahead of, one trained to write the reasoning first (arXiv 2510.16686 at 7B,
2605.29076 at 4B), so the reasoning has to earn its place against this arm.

The weights act before the gradient is clipped to norm 1: in a step whose gradient is clipped, the rows of that
step keep their relative weights, but the step as a whole counts no more than any other clipped step.

Every run writes run.json (settings, seed, commit, data hashes, losses per pass, an error if it failed) and
log.jsonl (one line per step) next to the adapters.
"""
import argparse
import json
import signal
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from common import git_commit, load, prompt_ids, read_jsonl, sha256  # noqa: E402
from danish_tax_rulings.task import ANSWER  # noqa: E402
from lora import TARGETS, add_lora, save_lora  # noqa: E402


def encode_exchange(tok, row, max_tokens):
    """(token ids, mask of the tokens the model wrote) for a whole tool exchange, or None when longer than max_tokens.

    The row holds the chat messages of one look-up attempt and the tool descriptions (danish_tax_rulings/exchanges.py).
    The text is written by the model's own chat template, so it is what the model saw and wrote when the attempt ran.
    Only the model's turns are marked: its text, its tool calls and the end-of-turn token. The system and user
    messages and every tool result are context the model reads and is not trained to produce.

    For each turn the function also checks that the tokens before it are exactly the prompt the server would send
    for that turn; a row where that does not hold is refused.
    """
    msgs = row["messages"]

    def text(m, start):
        return tok.apply_chat_template(m, tools=row["tools"], add_generation_prompt=start, enable_thinking=False, tokenize=False)

    full = text(msgs, False).removesuffix("\n")
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc.input_ids
    if len(ids) > max_tokens:
        return None
    mask = torch.zeros(len(ids), dtype=torch.bool)
    for k, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        before = text(msgs[:k], True)  # what the model has in front of it when it starts this turn
        end = len(text(msgs[:k + 1], False).removesuffix("\n"))
        prompt = tok(before, add_special_tokens=False).input_ids
        assert full.startswith(before) and ids[:len(prompt)] == prompt, f"{row['id']}: turn {k} does not continue its own prompt"
        for i in range(len(prompt), len(ids)):
            if enc.offset_mapping[i][1] > end:
                break
            mask[i] = True
    return torch.tensor(ids), mask


def encode(tok, row, max_tokens, answer_only=False):
    """(token ids, number of prompt tokens) for one chat row, or None when it is longer than max_tokens.

    With answer_only the target is the answer line alone ("Svar: Ja" or "Svar: Nej"), without the reasoning.
    A row with tool descriptions is a whole tool exchange and goes through encode_exchange.
    """
    if "tools" in row:
        assert not answer_only, f"{row['id']}: --answer-only is not built for tool exchanges"
        return encode_exchange(tok, row, max_tokens)
    system, user, target = row["messages"]
    assert (system["role"], user["role"], target["role"]) == ("system", "user", "assistant"), row["id"]
    prompt = prompt_ids(tok, system["content"], user["content"])
    text = f"Svar: {answer_of(row)}" if answer_only else target["content"]
    answer = tok(text, add_special_tokens=False).input_ids + [tok.eos_token_id]
    if len(prompt) + len(answer) > max_tokens:
        return None
    return torch.tensor(prompt + answer), len(prompt)


def trained(ids, n_prompt):
    """Positions of the tokens that are trained on: all after the prompt, or the marked ones of a tool exchange."""
    if isinstance(n_prompt, int):
        return torch.arange(n_prompt, len(ids), device=ids.device)
    return n_prompt.to(ids.device).nonzero()[:, 0]


def target_loss(model, ids, n_prompt, backward_scale=None, chunk=2048):
    """Mean cross-entropy on the trained tokens. With backward_scale set, also adds scale * gradient.

    `n_prompt` is the number of prompt tokens (everything after it is trained on), or for a tool exchange the mask
    of the tokens the model wrote.

    The vocabulary has about 248,000 entries, so the logits of a long target do not fit in memory at once. The
    output layer therefore runs on `chunk` positions at a time: each chunk's gradient is collected on the hidden
    states, and one backward pass then carries it through the rest of the model.
    """
    with torch.set_grad_enabled(backward_scale is not None):
        states = model.model(input_ids=ids[None]).last_hidden_state[0]
        if isinstance(n_prompt, int):  # the plain row keeps the slice it always had, so its numbers do not move
            hidden, targets = states[n_prompt - 1:-1], ids[n_prompt:]
        else:
            at = trained(ids, n_prompt)
            hidden, targets = states[at - 1], ids[at]
    h = hidden.detach().requires_grad_(backward_scale is not None)
    total = 0.0
    for i in range(0, len(targets), chunk):
        with torch.set_grad_enabled(backward_scale is not None):
            part = F.cross_entropy(model.lm_head(h[i:i + chunk]).float(), targets[i:i + chunk], reduction="sum") / len(targets)
        if backward_scale is not None:
            (part * backward_scale).backward()
        total += part.item()
    if backward_scale is not None:
        hidden.backward(h.grad)
    return total


def answer_of(row):
    """'Ja' or 'Nej': the last answer line of the row's target, read as the scoring script reads a model's answer."""
    found = ANSWER.findall(row["messages"][-1]["content"])
    assert found, row["id"]
    return found[-1].capitalize()


def answer_weights(answers):
    """Weight per answer: the rows of each answer get the same total weight, and the mean weight over rows is 1."""
    counts = {a: answers.count(a) for a in sorted(set(answers))}
    return {a: len(answers) / (len(counts) * n) for a, n in counts.items()}


def group_weights(keys):
    """Weight per 'group/answer' key: inside each group the answers get the same total weight, a group's total weight
    is its number of rows, and the mean weight over all rows is 1."""
    group = lambda k: k.rsplit("/", 1)[0]  # noqa: E731
    return {k: w for g in sorted(set(map(group, keys))) for k, w in answer_weights([k for k in keys if group(k) == g]).items()}


def batch_step(model, batch, device):
    """Mean loss of the rows in `batch`, each (token ids, prompt length, weight); adds the gradient of the weighted mean."""
    return sum(target_loss(model, ids.to(device), n, backward_scale=w / len(batch)) for ids, n, w in batch) / len(batch)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4, help="rows per optimizer step; they are run one at a time")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--max-tokens", type=int, default=20480)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weight-answers", action="store_true", help="weight rows so Ja and Nej pull equally; see the top of this file")
    ap.add_argument("--weight-groups", action="store_true", help="as --weight-answers, but inside each value of the rows' 'group' field: Ja and Nej pull equally within every group")
    ap.add_argument("--answer-only", action="store_true", help="train on the answer line alone, without the reasoning; see the top of this file")
    ap.add_argument("--revision", help="commit of --model on the Hub; the commit that was loaded is recorded either way")
    ap.add_argument("--no-grad-checkpoint", action="store_true", help="faster, needs far more memory on long rows")
    ap.add_argument("--allow-slow", action="store_true", help="run on a GPU without the fast linear-attention kernels")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)

    if a.dry:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        for name, path in (("train", a.train), ("validation", a.val)):
            rows = read_jsonl(path)
            enc = [encode(tok, r, 10 ** 9) for r in rows]
            total = sorted(len(ids) for ids, _ in enc)
            target = sorted(len(trained(ids, n)) for ids, n in enc)
            over = sum(t > a.max_tokens for t in total)
            print(f"{name}: {len(rows)} rows, {sum(total)} tokens; row median {total[len(total) // 2]}, longest {total[-1]}; "
                  f"target median {target[len(target) // 2]}, longest {target[-1]}; {over} rows over {a.max_tokens}")
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    record = {"args": vars(a), "commit": git_commit(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "torch": torch.__version__, "data": {"train": sha256(a.train), "val": sha256(a.val)}, "passes": []}

    def save_record():
        (out / "run.json").write_text(json.dumps(record, indent=1), encoding="utf-8")

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a stopped node raises here, so run.json records it
    try:
        torch.manual_seed(a.seed)
        tok, model, device = load(a.model, a.allow_slow, a.revision)
        record.update(device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu", model_revision=model.base_revision)
        sets = {}
        for name, path in (("train", a.train), ("val", a.val)):
            rows = read_jsonl(path)
            enc = [encode(tok, r, a.max_tokens, a.answer_only) for r in rows]
            sets[name] = [e for e in enc if e]
            if name == "train":
                answers = [answer_of(r) for r, e in zip(rows, enc) if e]
                groups = [r.get("group", "") for r, e in zip(rows, enc) if e]
            record[f"{name}_rows"] = len(sets[name])
            record[f"{name}_left_out"] = [r["id"] for r, e in zip(rows, enc) if not e]
            print(f"{name}: {len(sets[name])} rows, {len(rows) - len(sets[name])} left out as longer than {a.max_tokens} tokens")

        if a.weight_groups:
            answers = [f"{g}/{k}" for g, k in zip(groups, answers)]
        weight = group_weights(answers) if a.weight_groups else answer_weights(answers) if a.weight_answers else dict.fromkeys(answers, 1.0)
        record.update(answer_rows={k: answers.count(k) for k in sorted(set(answers))}, answer_weights=weight)
        sets["train"] = [(ids, n, weight[k]) for (ids, n), k in zip(sets["train"], answers)]
        print(f"rows per answer {record['answer_rows']}, weights {weight}")

        model.requires_grad_(False)
        adapted = add_lora(model, a.rank, a.alpha)
        params = [p for p in model.parameters() if p.requires_grad]
        record.update(adapted_layers=len(adapted), trainable_params=sum(p.numel() for p in params),
                      adapted_kinds=sorted({n.rpartition(".")[2] for n in adapted}))
        print(f"{len(adapted)} layers adapted ({', '.join(record['adapted_kinds'])}), {record['trainable_params']:,} trainable weights")
        if not a.no_grad_checkpoint:
            model.activation_checkpointing_enable()  # recompute activations in the backward pass instead of storing them
        model.train()  # no dropout in this model; train mode is what switches activation checkpointing on
        record["activation_checkpointing"] = bool(model.is_activation_checkpointing)
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        order = torch.Generator().manual_seed(a.seed)
        save_record()

        step, t0 = 0, time.time()
        with (out / "log.jsonl").open("a", encoding="utf-8") as log:
            for p in range(1, a.passes + 1):
                losses = []
                perm = torch.randperm(len(sets["train"]), generator=order).tolist()
                for b in range(0, len(perm), a.batch):
                    batch = [sets["train"][i] for i in perm[b:b + a.batch]]
                    step += 1
                    for g in opt.param_groups:
                        g["lr"] = a.lr * min(1.0, step / max(1, a.warmup))
                    loss = batch_step(model, batch, device)
                    norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    losses.append(loss)
                    log.write(json.dumps({"step": step, "pass": p, "loss": round(loss, 5), "grad_norm": round(norm, 4),
                                          "lr": opt.param_groups[0]["lr"], "tokens": sum(len(ids) for ids, _, _ in batch),
                                          "seconds": round(time.time() - t0, 1)}) + "\n")
                    log.flush()
                    if step % 10 == 0:
                        print(f"pass {p} step {step} loss {statistics.mean(losses[-10:]):.4f} {time.time() - t0:.0f}s", flush=True)
                model.eval()
                val = statistics.mean(target_loss(model, ids.to(device), n) for ids, n in sets["val"])
                model.train()
                adapter = out / f"adapter-pass{p}.safetensors"
                save_lora(model, adapter, a.rank, a.alpha, TARGETS)
                record["passes"].append({"pass": p, "steps": step, "train_loss": statistics.mean(losses), "val_loss": val,
                                         "seconds": round(time.time() - t0, 1), "adapter": adapter.name, "adapter_sha256": sha256(adapter)})
                if device == "cuda":
                    record["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                save_record()
                print(f"pass {p} done: train loss {statistics.mean(losses):.4f}, validation loss {val:.4f} -> {adapter}", flush=True)
        record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    except BaseException as e:  # a failed run keeps its record
        record["error"] = repr(e)[:1000]
        raise
    finally:
        save_record()


if __name__ == "__main__":
    main()
