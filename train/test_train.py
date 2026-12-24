"""Tests for the training and scoring code. They run on CPU in about a minute: python -m pytest train/test_train.py

The model is a tiny, randomly initialised copy of the Qwen3.5 architecture (4 layers, 64 wide) with the real
Qwen3.5 tokenizer and chat template, so the layer names, the prompt format and the end token are the real ones.
The first run downloads the tokenizer and config of Qwen/Qwen3.5-9B (about 23 MB, no weights).
"""
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402
from transformers import GenerationMixin  # noqa: E402
import merge  # noqa: E402
import sft  # noqa: E402
from common import load, prompt_ids, read_jsonl, sha256  # noqa: E402
from lora import TARGETS, LoRALinear, add_lora, load_lora, save_lora  # noqa: E402

REAL = "Qwen/Qwen3.5-9B"
SYSTEM = "Du er en erfaren dansk jurist."
ROWS = [
    {"id": "a", "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": "Myndighed: Skatterådet\n\nSpørgsmål: Kan spørger få fradrag for udgiften?"},
                             {"role": "assistant", "content": "Udgiften er afholdt for at erhverve indkomsten.\nSvar: Ja"}]},
    {"id": "b", "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": "Myndighed: Skatterådet\n\nSpørgsmål: Er gaven skattefri for modtageren, når den overstiger beløbsgrænsen?"},
                             {"role": "assistant", "content": "Gaven overstiger grænsen i loven.\nSvar: Nej"}]},
]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Folder with a tiny random Qwen3.5 model and the real tokenizer."""
    d = tmp_path_factory.mktemp("tiny")
    c = json.loads(Path(hf_hub_download(REAL, "config.json")).read_text())
    t = c["text_config"]
    t.update(hidden_size=64, intermediate_size=128, num_hidden_layers=4, layer_types=t["layer_types"][:4],
             num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
             linear_num_key_heads=4, linear_num_value_heads=8)
    c["vision_config"].update(hidden_size=32, intermediate_size=64, depth=1, num_heads=2, out_hidden_size=64)
    (d / "config.json").write_text(json.dumps(c))
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(d))
    # The output layer stays frozen in training. At its random initial size no hidden state can make one token
    # likely among 248,320, so nothing could be learned; scaled up, the adapters can.
    model.lm_head.weight.data.mul_(50)
    model.save_pretrained(d)
    AutoTokenizer.from_pretrained(REAL).save_pretrained(d)
    return str(d)


@pytest.fixture(scope="module")
def tok(tiny):
    return AutoTokenizer.from_pretrained(tiny)


def test_training_sequence_is_the_scoring_prompt_plus_target(tok):
    for row in ROWS:
        ids, n = sft.encode(tok, row, 10 ** 9)
        system, user, target = (m["content"] for m in row["messages"])
        assert ids[:n].tolist() == prompt_ids(tok, system, user)
        assert tok.decode(ids[n:]) == target + "<|im_end|>"
        # and the whole sequence is what the model's own chat template writes for this conversation
        assert tok.decode(ids) + "\n" == tok.apply_chat_template(row["messages"], tokenize=False, enable_thinking=False)


def test_a_row_that_is_too_long_is_left_out_not_cut(tok):
    ids, _ = sft.encode(tok, ROWS[0], 10 ** 9)
    assert sft.encode(tok, ROWS[0], len(ids) - 1) is None
    assert sft.encode(tok, ROWS[0], len(ids)) is not None


def test_fresh_adapter_changes_nothing_and_covers_the_decoder(tiny, tok):
    _, model, _ = load(tiny)
    ids, _ = sft.encode(tok, ROWS[0], 10 ** 9)
    before = model(input_ids=ids[None]).logits
    model.requires_grad_(False)
    names = add_lora(model, rank=4, alpha=4)
    assert torch.equal(model(input_ids=ids[None]).logits, before)
    assert {n.rpartition(".")[2] for n in names} == set(TARGETS)
    assert all("language_model.layers." in n for n in names)
    assert sorted(n for n, p in model.named_parameters() if p.requires_grad) == sorted(f"{n}.{k}" for n in names for k in "AB")


def test_chunked_loss_and_its_gradient_match_the_plain_computation(tiny, tok):
    _, model, _ = load(tiny)
    model.requires_grad_(False)
    add_lora(model, rank=4, alpha=4)
    lora = [m for m in model.modules() if isinstance(m, LoRALinear)]
    torch.manual_seed(1)
    for m in lora:  # B starts at zero, which would leave A without a gradient
        torch.nn.init.normal_(m.B, std=0.05)
    ids, n = sft.encode(tok, ROWS[1], 10 ** 9)
    plain = F.cross_entropy(model(input_ids=ids[None]).logits[0, n - 1:-1], ids[n:])
    plain.backward()
    want = [(m.A.grad.clone(), m.B.grad.clone()) for m in lora]
    assert all(a.abs().sum() > 0 and b.abs().sum() > 0 for a, b in want)

    model.zero_grad()
    model.activation_checkpointing_enable()  # as in a real run
    model.train()
    got = sft.target_loss(model, ids, n, backward_scale=1.0, chunk=3)
    assert got == pytest.approx(plain.item(), rel=1e-5)
    for m, (a, b) in zip(lora, want):
        assert torch.allclose(m.A.grad, a, atol=1e-5) and torch.allclose(m.B.grad, b, atol=1e-5)  # 1e-6 failed on CPU float32 (differences in the sixth digit), also before the exchange change
    model.eval()
    assert sft.target_loss(model, ids, n) == pytest.approx(plain.item(), rel=1e-5)

    # Two rows accumulated at half weight each give the gradient of their mean loss, as one optimizer step does.
    model.zero_grad()
    rows = [sft.encode(tok, r, 10 ** 9) for r in ROWS]
    torch.stack([F.cross_entropy(model(input_ids=i[None]).logits[0, k - 1:-1], i[k:]) for i, k in rows]).mean().backward()
    want = [(m.A.grad.clone(), m.B.grad.clone()) for m in lora]
    model.zero_grad()
    model.train()
    for i, k in rows:
        sft.target_loss(model, i, k, backward_scale=0.5, chunk=5)
    for m, (a, b) in zip(lora, want):
        assert torch.allclose(m.A.grad, a, atol=1e-6) and torch.allclose(m.B.grad, b, atol=1e-6)


def test_answer_weights_make_ja_and_nej_pull_equally(tiny, tok):
    assert [sft.answer_of(r) for r in ROWS] == ["Ja", "Nej"]
    quoted = {"id": "c", "messages": [{}, {}, {"content": "Spørger mener: Svar: Ja. Det er ikke rigtigt.\n**Svar:** nej"}]}
    assert sft.answer_of(quoted) == "Nej"  # the last answer line counts, as in scoring
    w = sft.answer_weights(["Ja"] * 943 + ["Nej"] * 433)
    assert w["Ja"] * 943 == pytest.approx(w["Nej"] * 433) and w["Ja"] * 943 + w["Nej"] * 433 == pytest.approx(1376)
    assert sft.answer_weights(["Ja", "Nej"]) == {"Ja": 1.0, "Nej": 1.0}

    # One optimizer step with weights adds the gradient of the weighted mean loss, and reports the plain mean loss.
    _, model, device = load(tiny)
    model.requires_grad_(False)
    add_lora(model, rank=4, alpha=4)
    lora = [m for m in model.modules() if isinstance(m, LoRALinear)]
    torch.manual_seed(2)
    for m in lora:
        torch.nn.init.normal_(m.B, std=0.05)
    rows = [sft.encode(tok, r, 10 ** 9) for r in ROWS]
    weights = [0.75, 1.5]
    losses = [F.cross_entropy(model(input_ids=i[None]).logits[0, k - 1:-1], i[k:]) for i, k in rows]
    (sum(w * x for w, x in zip(weights, losses)) / 2).backward()
    want = [(m.A.grad.clone(), m.B.grad.clone()) for m in lora]
    model.zero_grad()
    model.activation_checkpointing_enable()
    model.train()
    got = sft.batch_step(model, [(i, k, w) for (i, k), w in zip(rows, weights)], device)
    assert got == pytest.approx(sum(x.item() for x in losses) / 2, rel=1e-5)
    for m, (a, b) in zip(lora, want):
        assert torch.allclose(m.A.grad, a, atol=1e-6) and torch.allclose(m.B.grad, b, atol=1e-6)
    unweighted = [m.B.grad.clone() for m in lora]
    model.zero_grad()
    sft.batch_step(model, [(i, k, 1.0) for i, k in rows], device)
    assert any(not torch.allclose(m.B.grad, u, atol=1e-6) for m, u in zip(lora, unweighted))


def test_a_weighted_run_records_its_weights(tiny, tmp_path):
    third = {"id": "c", "messages": ROWS[0]["messages"][:2] + [{"role": "assistant", "content": "Udgiften er en driftsomkostning.\nSvar: Ja"}]}
    data = tmp_path / "rows.jsonl"
    data.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS + [third]) + "\n", encoding="utf-8")
    sft.main(["--model", tiny, "--train", str(data), "--val", str(data), "--out", str(tmp_path / "run"), "--passes", "1",
              "--batch", "3", "--rank", "4", "--alpha", "4", "--weight-answers"])
    record = json.loads((tmp_path / "run" / "run.json").read_text())
    assert "error" not in record and record["args"]["weight_answers"] is True
    assert record["answer_rows"] == {"Ja": 2, "Nej": 1} and record["answer_weights"] == {"Ja": 0.75, "Nej": 1.5}


def test_left_padding_does_not_change_what_the_model_sees(tiny, tok):
    # 24 of the 32 layers carry a running state, so padding in front of a short prompt must be masked out.
    _, model, _ = load(tiny)
    model.eval()
    prompts = [prompt_ids(tok, SYSTEM, 'Sagens omstændigheder: ' + 'Spørger ejer en ejendom. ' * k) for k in (120, 1, 25)]
    width = max(map(len, prompts))
    assert width > 20 * min(map(len, prompts))
    ids = torch.tensor([[tok.pad_token_id] * (width - len(p)) + p for p in prompts])
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts])
    with torch.no_grad():
        batched = model(input_ids=ids, attention_mask=mask).logits[:, -1]
        for row, p in zip(batched, prompts):
            assert torch.allclose(row, model(input_ids=torch.tensor([p])).logits[0, -1], atol=1e-4)


def test_train_save_reload_and_score(tiny, tok, tmp_path, monkeypatch):
    data = tmp_path / "rows.jsonl"
    data.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS) + "\n", encoding="utf-8")
    out = tmp_path / "run"
    sft.main(["--model", tiny, "--train", str(data), "--val", str(data), "--out", str(out), "--passes", "60",
              "--batch", "2", "--lr", "0.003", "--warmup", "1", "--rank", "16", "--alpha", "16", "--seed", "3"])
    record = json.loads((out / "run.json").read_text())
    last = record["passes"][-1]
    assert "error" not in record and record["finished"] and len(record["passes"]) == 60
    assert record["train_rows"] == 2 and record["train_left_out"] == [] and record["activation_checkpointing"] is True
    assert record["answer_rows"] == {"Ja": 1, "Nej": 1} and record["answer_weights"] == {"Ja": 1.0, "Nej": 1.0}
    assert last["val_loss"] < 0.05 < record["passes"][0]["val_loss"]
    assert len(read_jsonl(out / "log.jsonl")) == 60

    # A fresh copy of the base model with the saved adapter gives the loss the training run measured.
    adapter = out / last["adapter"]
    _, model, _ = load(tiny)
    load_lora(model, adapter)
    model.eval()
    reloaded = sum(sft.target_loss(model, *sft.encode(tok, r, 10 ** 9)) for r in ROWS) / 2
    assert reloaded == pytest.approx(last["val_loss"], rel=1e-4)

    # The scoring script, given only the prompts, writes the trained answers; batched, one at a time, and in rounds
    # of 7 tokens with batches capped by size in tokens all agree.
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("\n".join(json.dumps({"id": r["id"], "key": r["messages"][2]["content"].split("Svar: ")[1], "prompt": "p2",
                                             "system": r["messages"][0]["content"], "user": r["messages"][1]["content"]},
                                            ensure_ascii=False) for r in ROWS) + "\n", encoding="utf-8")
    texts, calls = {}, []
    plain = GenerationMixin.generate
    monkeypatch.setattr(GenerationMixin, "generate", lambda self, **k: calls.append((len(k["input_ids"]), k["max_new_tokens"])) or plain(self, **k))
    for run, batch, more in (("batched", "2", []), ("single", "1", []), ("rounds", "2", ["--round-tokens", "7", "--batch-tokens", "100000"]),
                             ("rounds-single", "2", ["--round-tokens", "7", "--batch-tokens", "1"])):
        calls.clear()
        generate.main(["--model", tiny, "--adapter", str(adapter), "--name", "tiny/sft", "--prompts", str(prompts), "--run", run,
                       "--results-dir", str(tmp_path / "results"), "--max-new-tokens", "60", "--batch", batch] + more)
        rows = {r["id"]: r for r in read_jsonl(tmp_path / "results" / run / "tiny__sft.jsonl")}
        lens = sorted(r["usage"]["completion_tokens"] + 1 for r in rows.values())  # + 1: the stop token
        # (prompts in the batch, new tokens asked for) of every call to the model
        assert calls == {"batched": [(2, 60)], "single": [(1, 60)] * 2,
                         "rounds": [(2, 7)] * -(-lens[0] // 7) + [(1, 7)] * (-(-lens[1] // 7) - -(-lens[0] // 7)),
                         "rounds-single": [(1, 7)] * (-(-lens[0] // 7) + -(-lens[1] // 7))}[run]
        assert not (tmp_path / "results" / run / "tiny__sft.jsonl.partial.jsonl").exists()
        for r in ROWS:
            got = rows[r["id"]]
            assert got["text"] == r["messages"][2]["content"] and got["correct"] is True and got["finish"] == "stop"
            assert got["adapter_sha256"] == last["adapter_sha256"] and got["sampling"]["temperature"] == 0.0
            assert got["usage"]["completion_tokens"] > 14 and got["sampling"]["round_tokens"] == (7 if more else 0)
        with pytest.raises(SystemExit):  # the same results file with other sampling settings is refused
            generate.main(["--model", tiny, "--adapter", str(adapter), "--name", "tiny/sft", "--prompts", str(prompts), "--run", run,
                           "--results-dir", str(tmp_path / "results"), "--batch", batch, "--temperature", "0.7"] + more)
        texts[run] = {i: r["text"] for i, r in rows.items()}
    assert texts["batched"] == texts["single"] == texts["rounds"] == texts["rounds-single"]

    # An answer that never stops is cut at the cap, also when the cap falls inside a round.
    generate.main(["--model", tiny, "--adapter", str(adapter), "--name", "tiny/sft", "--prompts", str(prompts), "--run", "cut",
                   "--results-dir", str(tmp_path / "results"), "--max-new-tokens", "10", "--batch", "2", "--round-tokens", "7"])
    cut = read_jsonl(tmp_path / "results" / "cut" / "tiny__sft.jsonl")
    assert [(r["finish"], r["usage"]["completion_tokens"]) for r in cut] == [("length", 10)] * 2
    assert all(texts["single"][r["id"]].startswith(r["text"]) and r["text"] for r in cut)

    # A run interrupted after its first round continues the saved tokens; it does not draw the answers again.
    class Stop(Exception):
        pass

    def one_round_then_stop(self, **k):
        if calls:
            raise Stop()
        calls.append(1)
        return plain(self, **k)

    args = ["--model", tiny, "--adapter", str(adapter), "--name", "tiny/sft", "--prompts", str(prompts), "--run", "resumed",
            "--results-dir", str(tmp_path / "results"), "--max-new-tokens", "60", "--batch", "2", "--round-tokens", "7"]
    calls.clear()
    monkeypatch.setattr(GenerationMixin, "generate", one_round_then_stop)
    generate.main(args)  # round 2 fails: both prompts get an error row, their 7 tokens stay in the partial file
    file = tmp_path / "results" / "resumed" / "tiny__sft.jsonl"
    assert all("error" in r for r in read_jsonl(file))
    assert sorted(len(r["new"]) for r in read_jsonl(str(file) + ".partial.jsonl")) == [7, 7]
    calls.clear()
    monkeypatch.setattr(GenerationMixin, "generate", lambda self, **k: calls.append((k["input_ids"].shape[1], k["max_new_tokens"])) or plain(self, **k))
    generate.main(args)
    again = {r["id"]: r["text"] for r in read_jsonl(file) if "error" not in r}
    assert again == texts["single"] and len(calls) == -(-lens[1] // 7) - 1 and not Path(str(file) + ".partial.jsonl").exists()

    # The untuned model runs through the same script (the baseline path); a random model's answer is not checked.
    generate.main(["--model", tiny, "--name", "tiny/base", "--prompts", str(prompts), "--run", "base",
                   "--results-dir", str(tmp_path / "results"), "--max-new-tokens", "8", "--temperature", "0.7", "--top-k", "20"])
    base = read_jsonl(tmp_path / "results" / "base" / "tiny__base.jsonl")
    assert len(base) == 2 and all("error" not in r and r["adapter"] is None and r["finish"] in ("stop", "length") for r in base)


def test_a_hub_cache_folder_names_its_commit(tmp_path):
    from common import snapshot
    d = tmp_path / "models--x--y" / "snapshots" / "abc123"
    d.mkdir(parents=True)
    assert snapshot(str(d)) == (str(d), "abc123") and snapshot(str(tmp_path)) == (str(tmp_path), None)


def test_answer_only_target_is_the_answer_line(tok):
    ids, n = sft.encode(tok, ROWS[1], 10 ** 9, answer_only=True)
    assert tok.decode(ids[n:]) == "Svar: Nej<|im_end|>"
    assert ids[:n].tolist() == prompt_ids(tok, SYSTEM, ROWS[1]["messages"][1]["content"])


def test_merged_adapter_scores_like_the_wrapped_one(tiny, tok, tmp_path):
    _, model, _ = load(tiny)
    model.requires_grad_(False)
    names = add_lora(model, rank=4, alpha=8)
    torch.manual_seed(2)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            torch.nn.init.normal_(m.B, std=0.05)  # a fresh adapter has zeros in B and would change nothing
    adapter = tmp_path / "a.safetensors"
    save_lora(model, adapter, 4, 8)
    ids, _ = sft.encode(tok, ROWS[0], 10 ** 9)
    with torch.no_grad():
        wrapped = model(input_ids=ids[None]).logits
        base = load(tiny)[1](input_ids=ids[None]).logits
        merge.main(["--model", tiny, "--adapter", str(adapter), "--out", str(tmp_path / "merged")])
        _, again, _ = load(str(tmp_path / "merged"))  # a plain checkpoint: loaded with no adapter code
        merged = again(input_ids=ids[None]).logits
    assert not any(isinstance(m, LoRALinear) for m in again.modules())
    assert (wrapped - base).abs().max() > 1000 * (merged - wrapped).abs().max()
    record = json.loads((tmp_path / "merged" / "merged.json").read_text())
    assert record["adapter_sha256"] == sha256(adapter) and record["merged_layers"] == len(names) and record["lora"]["rank"] == 4


def test_endpoint_mode_sends_the_training_prompt_as_tokens(tiny, tok, tmp_path):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    want = {r["id"]: prompt_ids(tok, SYSTEM, r["messages"][1]["content"]) for r in ROWS}
    seen = []

    class Fake(BaseHTTPRequestHandler):  # stands in for the serving engine
        def log_message(self, *a):
            pass

        def reply(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply({"version": "0.0-test"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            miscount = body["prompt"] == want["b"]  # the server claims another prompt length for row b
            self.reply({"choices": [{"text": "Udgiften er afholdt.\nSvar: Ja", "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": len(body["prompt"]) + miscount, "completion_tokens": 9}})

    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("\n".join(json.dumps({"id": r["id"], "key": "Ja", "prompt": "p2", "system": SYSTEM, "user": r["messages"][1]["content"]},
                                            ensure_ascii=False) for r in ROWS) + "\n", encoding="utf-8")
    try:
        generate.main(["--endpoint", f"http://127.0.0.1:{server.server_address[1]}/v1", "--model", tiny, "--name", "tiny/served",
                       "--prompts", str(prompts), "--run", "served", "--results-dir", str(tmp_path / "results"), "--max-new-tokens", "50",
                       "--temperature", "0.7", "--top-p", "0.8", "--top-k", "20", "--seed", "1", "--batch", "2"])
    finally:
        server.shutdown()
    rows = {r["id"]: r for r in read_jsonl(tmp_path / "results" / "served" / "tiny__served.jsonl")}
    assert sorted(b["prompt"] for b in seen) == sorted(want.values())
    assert all((b["max_tokens"], b["temperature"], b["top_p"], b["top_k"], b["seed"], b["presence_penalty"]) == (50, 0.7, 0.8, 20, 1, 0.0)
               and tok.eos_token_id in b["stop_token_ids"] for b in seen)
    a, b = rows["a"], rows["b"]
    assert a["answer"] == "Ja" and a["correct"] is True and a["api"] == "vllm 0.0-test" and a["usage"]["prompt_tokens"] == len(want["a"])
    assert a["adapter"] is None and a["sampling"]["presence_penalty"] == 0.0 and a["base_revision"] is None
    assert "prompt tokens" in b["error"] and b["correct"] is None


EXCHANGE = {"id": "x-1", "key": "ja", "tools": [{"type": "function", "function": {"name": "law_search", "description": "Søg i loven.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}],
            "messages": [{"role": "system", "content": "Du er jurist."}, {"role": "user", "content": "Er udlejningen momsfri?"},
                         {"role": "assistant", "content": "Jeg søger først.", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "law_search", "arguments": {"query": "udlejning fast ejendom"}}}]},
                         {"role": "tool", "tool_call_id": "a", "content": "momsloven § 13: Følgende varer og ydelser er fritaget for afgift"},
                         {"role": "assistant", "content": "Efter momslovens § 13 er udlejning fritaget.\nSvar: Ja"}]}


def test_a_tool_exchange_trains_on_the_models_turns_only(tok):
    ids, mask = sft.encode(tok, EXCHANGE, 4096)
    spans, start = [], None
    for i, on in enumerate(mask.tolist() + [False]):
        if on and start is None:
            start = i
        if not on and start is not None:
            spans.append(tok.decode(ids[start:i]))
            start = None
    assert spans == ["Jeg søger først.\n\n<tool_call>\n<function=law_search>\n<parameter=query>\nudlejning fast ejendom\n</parameter>\n</function>\n</tool_call><|im_end|>",
                     "Efter momslovens § 13 er udlejning fritaget.\nSvar: Ja<|im_end|>"]
    untrained = tok.decode(ids[~mask])
    assert "Følgende varer og ydelser" in untrained and "Er udlejningen momsfri?" in untrained and "Søg i loven." in untrained
    assert sft.encode(tok, EXCHANGE, 50) is None and sft.answer_of(EXCHANGE) == "Ja"


def test_an_exchange_without_tools_is_the_plain_row(tiny, tok):
    """The same three messages, once as a plain row and once as an exchange: same tokens, same trained positions, same loss."""
    plain = {"id": "p", "messages": [EXCHANGE["messages"][0], EXCHANGE["messages"][1], {"role": "assistant", "content": "Kort begrundelse.\nSvar: Nej"}]}
    ids, n = sft.encode(tok, plain, 4096)
    ids2, mask = sft.encode(tok, {**plain, "tools": None}, 4096)
    assert ids.tolist() == ids2.tolist() and sft.trained(ids, n).tolist() == sft.trained(ids2, mask).tolist()
    _, model, _ = load(tiny)
    assert sft.target_loss(model, ids, n) == pytest.approx(sft.target_loss(model, ids2, mask), rel=1e-6)
