"""Reinforcement learning on look-up attempts: one update of a LoRA adapter from one batch of fresh attempts.

    python train/rl.py update --rollouts attempts.jsonl --model Qwen/Qwen3.5-9B --adapter-in a0.safetensors \
        --adapter-out a1.safetensors --state-out a1.state.pt --lr 1e-5 --steps 4 --aim-weight 0.5 --log rl.jsonl
    python train/rl.py update --rollouts attempts.jsonl --model Qwen/Qwen3.5-9B --dry     # tokenizer only, no model loaded

The attempts come from danish_tax_rulings/run.py with --attempts: several per question, sampled at temperature 1 with
top-p 1 and top-k off by the model that --adapter-in describes. The next update starts from this one's adapter and,
with --state-in, from its optimizer state, so a series of updates is one AdamW run.

Reward of an attempt: 1 if its answer is the agency's, plus --aim-weight times its aim. Aim says how well the sections
the model opened match the provisions the agency lists (see `aim`).

Ported from prime-rl, as its defaults were described to us: the advantage is the reward minus the mean reward of the
attempts at the same question, not divided by the question's own spread; the loss weighs each token by how much more
or less likely the model has become to write it since the attempts were made, and leaves out tokens whose probability
has moved by more than --eps. Ours: the aim term, one scale for the whole batch, and splitting a batch into
--steps optimizer steps made of whole questions.

Examples are built by the converter and the masking of the supervised trainer (danish_tax_rulings/exchanges.py,
sft.encode), so only tokens the model wrote are trained on. An attempt that cannot be rebuilt as the text the server
saw is counted and left out of the loss. It still counts in its question's mean reward.

--shuffle-rewards is the control: the rewards are dealt out at random among the batch's attempts, so they keep their
distribution and lose their connection to what the model did.
"""
import argparse
import json
import os
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

T0 = time.time()  # the time to import torch is part of the start-up time in the log

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from common import load, read_jsonl  # noqa: E402
from danish_tax_rulings.exchanges import example  # noqa: E402
from danish_tax_rulings.task import LOOKUP_TRACKS, LOOKUP_VERSION, UPPER_BOUND_TRACKS  # noqa: E402
from lora import load_lora, save_lora  # noqa: E402
from sft import encode, trained  # noqa: E402

ITEMS = Path(__file__).resolve().parent.parent / "items" / "auto_skat_v6_sft_train_shuffled.jsonl"
# The server's count of written tokens and ours differ by a few on about one attempt in five, because text is written
# back into tokens after the server cut blank space or parsed a call. In 462 stored attempts all but one were within 10;
# that one had lost 3,934 tokens, so what we would train on is not what the model wrote.
SLACK = 10


def aim(row):
    """Harmonic mean of two shares: listed provisions that were opened, and opened sections that are listed."""
    opened, listed = {tuple(p) for p in row["opened"]}, {tuple(p) for p in row["listed"]}
    both = len(opened & listed)
    return 2 * both / (len(opened) + len(listed)) if both else 0.0  # the harmonic mean, written with the counts


def outcome(row):
    return 1.0 if row["reward"] >= 1 else 0.0


def reward(row, aim_weight=0.5):
    return outcome(row) + aim_weight * aim(row)


def advantages(rows, shuffle_seed=None, aim_weight=0.5):
    """(advantage of each row, or None where its question is dropped; stats).

    The advantage is the reward minus the mean reward of the question's attempts. Questions with one attempt, or whose
    attempts all have the same reward, say nothing about what works better and are dropped. All advantages are then
    divided by one number, their standard deviation over the batch. Dividing per question instead would blow small aim
    differences up to full size wherever all answers agree.

    With `shuffle_seed` the rewards are first dealt out at random among all attempts of the batch.
    """
    terms = [(outcome(r), aim_weight * aim(r)) for r in rows]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(terms)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["id"], []).append(i)
    out, from_outcome, from_aim, dropped = [None] * len(rows), 0.0, 0.0, 0
    for members in groups.values():
        rewards = [sum(terms[i]) for i in members]
        if len(members) < 2 or max(rewards) - min(rewards) < 1e-9:
            dropped += 1
            continue
        mean_outcome, mean_aim = (statistics.fmean(terms[i][k] for i in members) for k in (0, 1))
        for i in members:
            by_outcome, by_aim = terms[i][0] - mean_outcome, terms[i][1] - mean_aim
            out[i] = by_outcome + by_aim
            from_outcome += abs(by_outcome)
            from_aim += abs(by_aim)
    kept = [a for a in out if a is not None]
    scale = max(statistics.pstdev(kept), 1e-6) if kept else 1.0
    total = from_outcome + from_aim
    return [a if a is None else a / scale for a in out], {
        "groups_kept": len(groups) - dropped, "groups_dropped": dropped, "scale": scale,
        "share_outcome": from_outcome / total if total else 0.0, "share_aim": from_aim / total if total else 0.0}


def encode_attempt(tok, row, item, max_tokens):
    """(token ids, mask of the tokens the model wrote, our count of them minus the server's), or the reason to skip the row."""
    if row.get("error"):
        return "refused by the server"
    if row["forced"]:  # the last-call message changes how the template writes the earlier turns, so sft.encode refuses it
        return "answered in the last call with tools off"
    try:
        enc = encode(tok, example(row, item), max_tokens)
    except Exception as e:  # sft.encode or the chat template cannot rebuild the exchange
        return f"cannot be rebuilt ({type(e).__name__})"
    if enc is None:
        return f"over {max_tokens} tokens"
    ids, mask = enc
    if row.get("finish") == "length":
        mask[-1] = False  # cut off at the token limit: the template's end-of-turn token was not written by the model
    if not row.get("tokens"):
        return ids, mask, 0
    turn_starts = (mask[1:] & ~mask[:-1]).nonzero()[:, 0] + 1
    if turn_starts.tolist() != row["tokens"]["by_turn"]:
        return "another prompt token count than the server's"
    off = int(mask.sum()) - row["tokens"]["completion"]
    return (ids, mask, off) if abs(off) <= SLACK else f"written tokens differ by more than {SLACK} from the server's count"


def split_steps(rows, steps):
    """Row numbers of each optimizer step: whole questions, dealt out in turn, Ja questions first, so every step holds both answers."""
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["key"], r["id"]), []).append(i)
    parts = [[] for _ in range(steps)]
    for n, k in enumerate(sorted(groups, key=lambda k: k[0])):  # a stable sort: within an answer the file's order stays
        parts[n % steps] += groups[k]
    return [p for p in parts if p]


def token_loss(logp, old_logp, advantage, eps=0.3):
    """Sum over tokens of -(advantage * pi / mu), counted only where |pi - mu| <= eps. Also returns pi / mu and what was counted.

    `logp` are the log-probabilities of the written tokens now (pi), `old_logp` those at the start of the update (mu).
    """
    old_logp = old_logp.detach()
    ratio = (logp - old_logp).exp()
    counted = (logp.detach().exp() - old_logp.exp()).abs() <= eps
    return -(advantage * ratio * counted).sum(), ratio.detach(), counted


def written_states(model, ids, mask):
    """The hidden state in front of each token the model wrote, and those tokens (as in sft.target_loss)."""
    at = trained(ids, mask)
    return model.model(input_ids=ids[None]).last_hidden_state[0][at - 1], ids[at]


def log_probs(model, hidden, targets):
    return -F.cross_entropy(model.lm_head(hidden).float(), targets, reduction="none")


@torch.no_grad()
def row_log_probs(model, ids, mask, chunk=2048):
    """Log-probability of every token the model wrote in one attempt."""
    hidden, targets = written_states(model, ids, mask)
    return torch.cat([log_probs(model, hidden[i:i + chunk], targets[i:i + chunk]) for i in range(0, len(targets), chunk)])


def row_backward(model, ids, mask, advantage, tokens_in_step, old_logp=None, eps=0.3, chunk=2048):
    """Add one attempt's gradient. Returns (its part of the step's loss, sum of pi / mu, tokens left out, sum of |log(pi / mu)|).

    Without `old_logp` the start of the update is now, so mu is pi. The output layer runs on `chunk` positions at a
    time, for the reason given in sft.target_loss.
    """
    hidden, targets = written_states(model, ids, mask)
    h = hidden.detach().requires_grad_(True)
    loss = ratios = shift = 0.0
    left_out = 0
    for i in range(0, len(targets), chunk):
        logp = log_probs(model, h[i:i + chunk], targets[i:i + chunk])
        part, ratio, counted = token_loss(logp, logp if old_logp is None else old_logp[i:i + chunk], advantage, eps)
        (part / tokens_in_step).backward()
        loss += part.item() / tokens_in_step
        ratios += ratio.sum().item()
        shift += ratio.log().abs().sum().item()  # a mean ratio near 1 hides shifts that cancel; this does not
        left_out += int((~counted).sum())
    hidden.backward(h.grad)
    return loss, ratios, left_out, shift


def read_attempts(path, items_path):
    """The attempts and their questions; stops when the file holds something that must not be trained on."""
    rows, items = read_jsonl(path), {r["id"]: r for r in read_jsonl(items_path)}
    for r in rows:
        if r["id"] not in items:
            raise SystemExit(f"{r['id']} is not a question in {items_path}")
        if r["track"] in UPPER_BOUND_TRACKS:
            raise SystemExit(f"{r['id']}: track {r['track']} is an upper bound that was shown the council's cited rulings; it is never trained on")
        if r["track"] not in LOOKUP_TRACKS or r["lookup_version"] != LOOKUP_VERSION:
            raise SystemExit(f"{r['id']}: track {r['track']}, look-up version {r['lookup_version']}; needed: a look-up track, version {LOOKUP_VERSION}")
        s = r.get("sampling")
        if s and (s.get("temperature"), s.get("top_p")) != (1.0, 1.0) or s and s.get("top_k") not in (-1, 0):
            raise SystemExit(f"{r['id']} was not sampled at temperature 1, top-p 1 and top-k off: {s}")
    return rows, items


def save_atomically(write, path):
    """Write beside the target and rename, so that a file with the final name is always whole."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write(f"{path}.part")
    os.replace(f"{path}.part", path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["update"])
    ap.add_argument("--rollouts", required=True, help="attempts from danish_tax_rulings/run.py --attempts")
    ap.add_argument("--items", default=str(ITEMS), help="the questions: an attempt does not hold its prompt, so it is rebuilt from here")
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--adapter-in")
    ap.add_argument("--adapter-out")
    ap.add_argument("--state-in", help="optimizer state of the previous update; without it the optimizer starts fresh")
    ap.add_argument("--state-out")
    ap.add_argument("--log", help="one JSON line per phase and optimizer step is added to this file")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--aim-weight", type=float, default=0.5)
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("--shuffle-rewards", type=int, metavar="SEED", help="the control arm; see the top of this file")
    ap.add_argument("--max-tokens", type=int, default=20480)
    ap.add_argument("--allow-slow", action="store_true")
    ap.add_argument("--dry", action="store_true", help="print rewards, advantages and token counts; loads the tokenizer only")
    a = ap.parse_args(argv)
    if not a.dry and not (a.adapter_in and a.adapter_out and a.state_out and a.log):
        ap.error("an update needs --adapter-in, --adapter-out, --state-out and --log")

    rows, items = read_attempts(a.rollouts, a.items)
    if not rows:
        raise SystemExit("no attempts")
    if a.dry:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
    else:
        tok, model, device = load(a.model, a.allow_slow, a.revision)
        model.requires_grad_(False)
        cfg = load_lora(model, a.adapter_in)
        params = [p for p in model.parameters() if p.requires_grad]
        model.activation_checkpointing_enable()  # as in sft.py
        model.train()
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        updates = 0
        if a.state_in:
            state = torch.load(a.state_in, map_location=device, weights_only=True)
            opt.load_state_dict(state["optimizer"])
            updates = state["updates"]
        for g in opt.param_groups:
            g["lr"] = a.lr  # loading the state brings the previous update's rate back
    started = time.time() - T0

    def write(**line):
        line = {k: round(v, 6) if isinstance(v, float) else v for k, v in line.items()}
        print(json.dumps(line, ensure_ascii=False), flush=True)
        if a.log:
            Path(a.log).parent.mkdir(parents=True, exist_ok=True)
            with open(a.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

    t = time.time()
    adv, stats = advantages(rows, a.shuffle_rewards, a.aim_weight)
    batch, skipped, lost, differ = [], Counter(), 0.0, 0
    for r, x in zip(rows, adv):
        if x is None:
            continue
        enc = encode_attempt(tok, r, items[r["id"]], a.max_tokens)
        if isinstance(enc, str):
            skipped[enc] += 1
            lost += abs(x)
        else:
            ids, mask, off = enc
            differ += off != 0
            batch.append({"id": r["id"], "key": r["key"], "ids": ids, "mask": mask, "advantage": x, "tokens": int(mask.sum())})
    whole = sum(abs(x) for x in adv if x is not None)
    write(event="batch", attempts=len(rows), reward_mean=statistics.fmean(reward(r, a.aim_weight) for r in rows),
          right=statistics.fmean(outcome(r) for r in rows), aim=statistics.fmean(aim(r) for r in rows), **stats,
          rows=len(batch), skipped=dict(skipped), share_of_advantage_skipped=lost / whole if whole else 0.0, written_count_differs=differ,
          tokens=sum(len(b["ids"]) for b in batch), trained_tokens=sum(b["tokens"] for b in batch),
          longest=max((len(b["ids"]) for b in batch), default=0), shuffled=a.shuffle_rewards is not None,
          start_seconds=started, encode_seconds=time.time() - t)
    if a.dry:
        for i in dict.fromkeys(r["id"] for r in rows):
            print(i, "rewards", [round(reward(r, a.aim_weight), 2) for r in rows if r["id"] == i],
                  "advantages", [None if x is None else round(x, 2) for r, x in zip(rows, adv) if r["id"] == i])
        return

    parts = split_steps(batch, a.steps)
    t = time.time()
    later = [i for p in parts[1:] for i in p]
    for i in later:  # mu of steps 2 and on, before step 1 changes the weights
        batch[i]["old"] = row_log_probs(model, batch[i]["ids"].to(device), batch[i]["mask"])
    if device == "cuda":
        torch.cuda.synchronize()
    write(event="mu", rows=len(later), tokens=sum(len(batch[i]["ids"]) for i in later), seconds=time.time() - t)

    for n, part in enumerate(parts, 1):
        t = time.time()
        tokens = sum(batch[i]["tokens"] for i in part)
        done = [row_backward(model, b["ids"].to(device), b["mask"], b["advantage"], tokens, b.get("old"), a.eps) for b in (batch[i] for i in part)]
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        loss, ratios, left_out, shift = map(sum, zip(*done))
        write(event="step", update=updates + 1, step=n, loss=loss, ratio=ratios / tokens, shift=shift / tokens, left_out=left_out / tokens, grad_norm=norm, lr=a.lr,
              rows=len(part), questions=len({batch[i]["id"] for i in part}), tokens=sum(len(batch[i]["ids"]) for i in part),
              trained_tokens=tokens, seconds=time.time() - t)

    t = time.time()
    save_atomically(lambda p: torch.save({"optimizer": opt.state_dict(), "updates": updates + 1}, p), a.state_out)
    save_atomically(lambda p: save_lora(model, p, cfg["rank"], cfg["alpha"], cfg["targets"]), a.adapter_out)
    peak = {"peak_mem_gib": torch.cuda.max_memory_allocated() / 2 ** 30, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30} if device == "cuda" else {}
    write(event="done", update=updates + 1, optimizer_steps=len(parts), **peak, save_seconds=time.time() - t, total_seconds=time.time() - T0)


if __name__ == "__main__":
    main()
