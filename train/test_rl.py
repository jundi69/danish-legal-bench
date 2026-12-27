"""Tests for the reinforcement-learning step (rl.py) and its question sets (tools/rl_sets.py).

    python -m pytest train/test_rl.py

On CPU, with the tiny random model of test_train.py and short made-up attempts; no real model is loaded.
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "tools")]
import rl  # noqa: E402
import rl_sets  # noqa: E402
from common import load, read_jsonl  # noqa: E402
from danish_tax_rulings.exchanges import example  # noqa: E402
from danish_tax_rulings.task import LAST_CALL  # noqa: E402
from lora import LoRALinear, add_lora, save_lora  # noqa: E402
from test_train import tiny, tok  # noqa: E402,F401  (fixtures)

A, B, C, D = ["momsloven", "13"], ["momsloven", "37"], ["ligningsloven", "16"], ["ligningsloven", "7"]
ITEMS = [{"id": i, "outcome_class": k, "authority": "Skatterådet", "case_decided": "2020-01-01", "context": "Spørger udlejer et hus.", "question": q}
         for i, k, q in (("q1", "ja", "Er udlejningen momsfri?"), ("q2", "nej", "Er der fradrag?"))]


def attempt(id="q1", right=True, opened=(A,), listed=(A, B), **more):
    """A row as danish_tax_rulings/run.py --attempts writes it, with one search and a short answer."""
    key = {"q1": "ja", "q2": "nej"}.get(id, "ja")
    said = key if right else {"ja": "nej", "nej": "ja"}[key]
    reply = f"Efter {opened[0][0] if opened else 'loven'}.\nSvar: {said.capitalize()}"
    call = {"id": "c1", "type": "function", "function": {"name": "law_search", "arguments": json.dumps({"query": "udlejning"})}}
    return {"id": id, "key": key, "track": "lookup_must", "lookup_version": rl.LOOKUP_VERSION, "reward": float(right), "opened": list(opened), "listed": list(listed),
            "transcript": [{"role": "assistant", "content": "Jeg søger.", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c1", "content": "momsloven § 13"},
                           {"role": "assistant", "content": reply}],
            "reply": reply, "forced": False, "finish": "stop", "error": None, "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": -1}, **more}


def test_aim():
    assert rl.aim(attempt(opened=[A, B], listed=[A, B])) == 1.0
    assert rl.aim(attempt(opened=[], listed=[A])) == 0.0 and rl.aim(attempt(opened=[A], listed=[])) == 0.0 and rl.aim(attempt(opened=[], listed=[])) == 0.0
    assert rl.aim(attempt(opened=[C], listed=[A])) == 0.0
    # 1 of 4 listed opened (0.25), 1 of 2 opened is listed (0.5): harmonic mean 1/3
    assert rl.aim(attempt(opened=[A, ["statsskatteloven", "4"]], listed=[A, B, C, D])) == pytest.approx(2 * 0.25 * 0.5 / 0.75)
    assert rl.aim(attempt(opened=[A, A, A], listed=[A])) == 1.0  # the parts of a long section are one section


def test_reward():
    assert rl.reward(attempt(opened=[A], listed=[A])) == 1.5 and rl.reward(attempt(right=False, opened=[A], listed=[A])) == 0.5
    assert rl.reward(attempt(opened=[], listed=[A])) == 1.0 and rl.reward(attempt(right=False, opened=[])) == 0.0
    assert rl.reward(attempt(opened=[A], listed=[A]), aim_weight=0.0) == 1.0


def test_advantages_use_the_question_mean_and_one_scale_for_the_batch():
    rows = [attempt("mixed", True, []), attempt("mixed", False, []), attempt("mixed", False, []), attempt("mixed", False, []),  # rewards 1 0 0 0
            attempt("agree", True, [A], [A]), attempt("agree", True, []),  # both right, aim 1 and 0: rewards 1.5 1
            attempt("same", True, [A]), attempt("same", True, [A]), attempt("alone", True, [A])]
    adv, stats = rl.advantages(rows)
    raw = [0.75, -0.25, -0.25, -0.25, 0.25, -0.25]
    scale = statistics.pstdev(raw)
    assert adv[:6] == pytest.approx([x / scale for x in raw]) and adv[6:] == [None] * 3
    assert statistics.pstdev(adv[:6]) == pytest.approx(1.0)
    assert abs(adv[4]) < abs(adv[0])  # a question where only aim differs is not blown up to the size of one where the answers differ
    assert (stats["groups_kept"], stats["groups_dropped"]) == (2, 2) and stats["scale"] == pytest.approx(scale)
    assert stats["share_outcome"] == pytest.approx(1.5 / 2.0) and stats["share_aim"] == pytest.approx(0.5 / 2.0)
    assert rl.advantages(rows[6:]) == ([None] * 3, {"groups_kept": 0, "groups_dropped": 2, "scale": 1.0, "share_outcome": 0.0, "share_aim": 0.0})


def test_shuffled_rewards_keep_their_distribution_and_lose_the_link():
    rows = [attempt(f"q{q}", right=k < 4, opened=[A] if k % 2 else []) for q in range(8) for k in range(8)]
    plain, stats = rl.advantages(rows)
    mixed, mixed_stats = rl.advantages(rows, shuffle_seed=1)
    assert mixed == rl.advantages(rows, shuffle_seed=1)[0] != rl.advantages(rows, shuffle_seed=2)[0]

    def link(adv):  # mean advantage of right answers minus that of wrong ones
        return statistics.fmean(x for x, r in zip(adv, rows) if r["reward"]) - statistics.fmean(x for x, r in zip(adv, rows) if not r["reward"])
    assert link(plain) > 1.5 and abs(link(mixed)) < 0.5

    # In a batch of one question the shuffle can only change the order, so the advantages must be the same numbers.
    one = rows[:8]
    a, b = rl.advantages(one)[0], rl.advantages(one, shuffle_seed=3)[0]
    assert a != b and sorted(a) == pytest.approx(sorted(b))


def test_the_loss_at_the_start_is_reward_weighted_log_likelihood():
    logits = torch.randn(5, 7, generator=torch.Generator().manual_seed(0), requires_grad=True)
    targets = torch.tensor([0, 3, 6, 2, 2])
    logp = torch.log_softmax(logits, -1)[range(5), targets]
    loss, ratio, counted = rl.token_loss(logp, logp, -1.7)
    got, = torch.autograd.grad(loss, logits, retain_graph=True)
    want, = torch.autograd.grad(-(-1.7 * logp).sum(), logits)
    assert torch.allclose(got, want, atol=1e-6) and ratio.tolist() == [1.0] * 5 and counted.all()


def test_a_token_that_moved_too_far_contributes_nothing():
    logp = torch.tensor([0.9, 0.5, 0.1]).log().requires_grad_(True)
    old = torch.tensor([0.5, 0.4, 0.45]).log()  # moved by 0.4, 0.1 and -0.35
    loss, ratio, counted = rl.token_loss(logp, old, 2.0, eps=0.3)
    loss.backward()
    assert counted.tolist() == [False, True, False] and loss.item() == pytest.approx(-2.0 * 0.5 / 0.4)
    assert logp.grad.tolist() == pytest.approx([0.0, -2.0 * 0.5 / 0.4, 0.0])  # d(pi / mu) / d log pi = pi / mu


def test_steps_hold_whole_questions_and_both_answers():
    rows = [{"id": f"{k}{q}", "key": k} for q in range(4) for k in ("ja", "nej") for _ in range(3)]
    parts = rl.split_steps(rows, 4)
    assert sorted(i for p in parts for i in p) == list(range(24))
    assert all(Counter(rows[i]["key"] for i in p) == {"ja": 3, "nej": 3} and len({rows[i]["id"] for i in p}) == 2 for p in parts)
    assert len(rl.split_steps(rows[:6], 4)) == 2  # fewer questions than steps: no empty step


def test_an_attempt_becomes_the_text_the_server_saw_or_is_skipped(tok):  # noqa: F811
    row, item = attempt(), ITEMS[0]
    ids, mask, _ = rl.encode_attempt(tok, row, item, 4096)
    ex = example(row, item)
    by_turn = [len(tok(tok.apply_chat_template(ex["messages"][:k], tools=ex["tools"], add_generation_prompt=True, enable_thinking=False, tokenize=False),
                       add_special_tokens=False).input_ids) for k in (2, 4)]
    n = int(mask.sum())
    assert tok.decode(ids[mask]).endswith("Svar: Ja<|im_end|>") and "momsloven § 13" not in tok.decode(ids[mask])
    assert rl.encode_attempt(tok, {**row, "tokens": {"by_turn": by_turn, "completion": n + 1}}, item, 4096)[2] == -1
    # cut off at the token limit: the end-of-turn token was added by the template and is not trained on
    cut = rl.encode_attempt(tok, {**row, "finish": "length", "tokens": {"by_turn": by_turn, "completion": n - 1}}, item, 4096)
    assert cut[2] == 0 and tok.decode(cut[0][cut[1]]).endswith("Svar: Ja")
    skipped = [{**row, "error": "HTTP 400"}, {**row, "forced": True}, {**row, "tokens": {"by_turn": [by_turn[0], by_turn[1] + 1], "completion": n}},
               {**row, "tokens": {"by_turn": by_turn, "completion": n + 500}}]
    assert all(isinstance(rl.encode_attempt(tok, r, item, 4096), str) for r in skipped)
    assert rl.encode_attempt(tok, row, item, 100) == "over 100 tokens"
    # and a forced attempt could not be trained on anyway: the converter's text is not what the server saw
    forced = {**row, "transcript": row["transcript"][:2] + [{"role": "user", "content": LAST_CALL}, row["transcript"][-1]]}
    assert "cannot be rebuilt" in rl.encode_attempt(tok, forced, item, 4096)


def noisy_model(folder):
    _, model, _ = load(folder)
    model.requires_grad_(False)
    add_lora(model, rank=4, alpha=4)
    torch.manual_seed(1)
    layers = [m for m in model.modules() if isinstance(m, LoRALinear)]
    for m in layers:
        torch.nn.init.normal_(m.B, std=0.05)
    return model, layers


def test_the_chunked_gradient_matches_the_plain_computation(tiny, tok):  # noqa: F811
    model, layers = noisy_model(tiny)
    ids, mask, _ = rl.encode_attempt(tok, attempt(), ITEMS[0], 4096)
    old = rl.row_log_probs(model, ids, mask, chunk=5) - 0.1  # as if the model had become a little surer since
    hidden, targets = rl.written_states(model, ids, mask)
    loss = rl.token_loss(rl.log_probs(model, hidden, targets), old, 0.7)[0] / 50
    loss.backward()
    want = [(m.A.grad.clone(), m.B.grad.clone()) for m in layers]
    model.zero_grad()
    model.activation_checkpointing_enable()
    model.train()
    got, ratios, left_out, shift = rl.row_backward(model, ids, mask, 0.7, 50, old, chunk=3)
    assert shift / len(targets) == pytest.approx(0.1, rel=1e-3)
    assert got == pytest.approx(loss.item(), rel=1e-4) and left_out == 0 and ratios / len(targets) == pytest.approx(torch.tensor(0.1).exp().item(), rel=1e-3)
    assert all(torch.allclose(m.A.grad, a, atol=1e-5) and torch.allclose(m.B.grad, b, atol=1e-5) for m, (a, b) in zip(layers, want))
    assert any(b.abs().max() > 1e-4 for _, b in want)


def test_two_updates_and_the_control(tiny, tmp_path, capsys):  # noqa: F811
    model, _ = noisy_model(tiny)
    first = tmp_path / "a0.safetensors"
    save_lora(model, first, 4, 4)
    rows = [attempt("q1", True, [A]), attempt("q1", False, [C]), attempt("q1", True, [A, B]),
            attempt("q2", True, [B]), attempt("q2", False, []), attempt("q2", False, [B], forced=True)]
    rollouts, items = tmp_path / "rollouts.jsonl", tmp_path / "items.jsonl"
    rollouts.write_text("".join(json.dumps({**r, "attempt": n}) + "\n" for n, r in enumerate(rows)), encoding="utf-8")
    items.write_text("".join(json.dumps(r) + "\n" for r in ITEMS), encoding="utf-8")

    def update(name, start, *more):
        rl.main(["update", "--rollouts", str(rollouts), "--items", str(items), "--model", tiny, "--adapter-in", str(start), "--steps", "2", "--lr", "0.001",
                 "--adapter-out", str(tmp_path / f"{name}.safetensors"), "--state-out", str(tmp_path / f"{name}.pt"), "--log", str(tmp_path / f"{name}.jsonl"), *more])
        return load_file(tmp_path / f"{name}.safetensors"), torch.load(tmp_path / f"{name}.pt", weights_only=True), {}, read_jsonl(tmp_path / f"{name}.jsonl")

    start = load_file(first)
    one, state, _, log = update("a1", first)
    assert set(one) == set(start) and any(not torch.equal(one[k], start[k]) for k in start)
    assert [e["event"] for e in log] == ["batch", "mu", "step", "step", "done"]
    assert (log[0]["rows"], log[0]["skipped"], log[0]["groups_kept"]) == (5, {"answered in the last call with tools off": 1}, 2)
    assert log[0]["share_of_advantage_skipped"] > 0 and log[1]["rows"] == log[3]["rows"] and log[2]["rows"] + log[3]["rows"] == 5
    assert log[2]["ratio"] == 1.0 and log[2]["left_out"] == 0.0 and log[3]["ratio"] != 1.0 and all(e["grad_norm"] > 0 for e in log[2:4])
    assert state["updates"] == 1 and all(s["step"] == 2 for s in state["optimizer"]["state"].values())

    # The second update goes on from the first one's optimizer state, at the rate it is given.
    two, state, _, log = update("a2", tmp_path / "a1.safetensors", "--state-in", str(tmp_path / "a1.pt"), "--lr", "0.0005")
    assert state["updates"] == 2 and all(s["step"] == 4 for s in state["optimizer"]["state"].values())
    assert state["optimizer"]["param_groups"][0]["lr"] == 0.0005 and log[2]["update"] == 2
    fresh, *_ = update("a2_fresh", tmp_path / "a1.safetensors", "--lr", "0.0005")
    assert any(not torch.equal(two[k], fresh[k]) for k in two)

    control, _, _, log = update("shuffled", first, "--shuffle-rewards", "5")
    assert log[0]["shuffled"] is True and any(not torch.equal(control[k], one[k]) for k in one)

    # Nothing to learn from (no question with different rewards): no optimizer step, the adapter comes out as it went in.
    rollouts.write_text("".join(json.dumps(attempt("q1")) + "\n" for _ in range(3)), encoding="utf-8")
    same, _, _, log = update("same", tmp_path / "a1.safetensors", "--state-in", str(tmp_path / "a1.pt"))
    assert all(torch.equal(same[k], one[k]) for k in one) and log[-1]["optimizer_steps"] == 0

    capsys.readouterr()
    rl.main(["update", "--rollouts", str(rollouts), "--items", str(items), "--model", tiny, "--dry"])
    assert '"groups_dropped": 1' in capsys.readouterr().out
    for bad in ({"sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 20}}, {"sampling": {"temperature": 0.7, "top_p": 1.0, "top_k": -1}},
                {"lookup_version": 1}, {"id": "not a question"}):
        rollouts.write_text(json.dumps({**attempt(), **bad}) + "\n", encoding="utf-8")
        with pytest.raises(SystemExit):
            rl.main(["update", "--rollouts", str(rollouts), "--items", str(items), "--model", tiny, "--dry"])


def made_up_pool(n_ja=400, n_nej=250):
    return [{"id": f"{a}{i}", "outcome_class": a} for a, n in (("ja", n_ja), ("nej", n_nej)) for i in range(n)]


def test_question_sets():
    items = made_up_pool()
    used = {f"ja{i}" for i in range(60)} | {f"nej{i}" for i in range(50)}
    score, pool = rl_sets.split(items, used)
    assert (score, pool) == rl_sets.split(items, used)
    ids = {r["id"] for r in score}
    assert Counter(r["outcome_class"] for r in score) == {"ja": 150, "nej": 150} and not ids & used
    assert not ids & {r["id"] for r in pool} and len(pool) + len(score) == len(items) and used <= {r["id"] for r in pool}


def test_the_schedule_deals_every_question_before_any_comes_again():
    pool = made_up_pool(10, 7)
    updates = [[r["id"] for r in rl_sets.questions(pool, i, 3, seed=4)] for i in range(1, 15)]
    assert updates[4] == [r["id"] for r in rl_sets.questions(pool, 5, 3, seed=4)] != [r["id"] for r in rl_sets.questions(pool, 5, 3, seed=5)]
    assert all(len(set(u)) == 6 and sum(i.startswith("ja") for i in u) == 3 for u in updates)  # also where a pile runs out in the middle
    nej = Counter(i for u in updates for i in u if i.startswith("nej"))
    assert set(nej.values()) == {6} and len(nej) == 7  # 14 updates of 3 = 6 full passes over 7 questions


REAL_ITEMS = rl_sets.ITEMS / "auto_skat_v6_sft_train_shuffled.jsonl"
ARM_A = HERE.parent / ".pod/smoke/score/result_warm3/unpack/out/arm_a.jsonl"


@pytest.mark.skipif(not (REAL_ITEMS.exists() and ARM_A.exists()), reason="the training pool and the warm-start file are not in git")
def test_the_real_question_sets(tmp_path, capsys):
    rl_sets.main(["--used", str(ARM_A), "--out-dir", str(tmp_path), "--updates", "1", "2", "--per-answer", "16"])
    print(capsys.readouterr().out)
    score = rl_sets.read(tmp_path / "rl_score_items.jsonl")
    ids, used = {r["id"] for r in score}, {r["id"] for r in rl_sets.read(ARM_A)}
    updates = {r["id"] for i in (1, 2) for r in rl_sets.read(tmp_path / f"update_{i}.jsonl")}
    assert Counter(r["outcome_class"] for r in score) == {"ja": 150, "nej": 150} and len(ids) == 300
    assert not ids & used and len(updates) == 64 and not updates & ids
    banned = {r["id"] for p in rl_sets.ITEMS.glob("*.jsonl") if "test" in p.name or p.name.endswith("_val.jsonl") for r in rl_sets.read(p)}
    assert banned and not banned & (ids | updates)
