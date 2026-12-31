"""Shared by the scripts in this folder, so that training and scoring load the model and build the prompt the same way."""
import hashlib
import json
import logging
import subprocess
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
from transformers.utils.import_utils import is_causal_conv1d_available, is_flash_linear_attention_available


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    try:
        root = Path(__file__).resolve().parent
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, text=True).strip()
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip() + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


class _SlowKernel(logging.Handler):
    def emit(self, record):
        if "falling back to its reference" in record.getMessage():
            raise RuntimeError(record.getMessage() + " Fix the install or pass --allow-slow.")


def refuse_slow_kernels():
    """Stop a GPU run that would use the slow path of Qwen3.5's linear-attention layers (24 of its 32 layers).

    Transformers runs them on a reference implementation, correct but slow, when flash-linear-attention or
    causal-conv1d is missing or does not support the inputs, and says so in a warning. Missing packages are caught
    before the weights load; the warning itself is turned into an error at the first forward pass.
    """
    if not (is_flash_linear_attention_available() and is_causal_conv1d_available()):
        raise RuntimeError("flash-linear-attention and causal-conv1d are not both installed; install them or pass --allow-slow")
    logging.getLogger("transformers.integrations.hub_kernels").addHandler(_SlowKernel())


def snapshot(model_name, revision=None):
    """(folder, commit) of a Hub model. `revision` pins the commit; without it the newest one is fetched.

    The commit is read from the folder the files were loaded from, so a results file records what really ran and
    not what was asked for. A local folder is returned as it is; its commit is known only when it is a folder of
    the Hub cache (.../snapshots/<commit>).
    """
    if Path(model_name).is_dir():
        p = Path(model_name)
        return str(model_name), p.name if p.parent.name == "snapshots" else None
    from huggingface_hub import snapshot_download
    path = snapshot_download(model_name, revision=revision)
    return path, Path(path).name


def load(model_name, allow_slow=False, revision=None):
    """Tokenizer and model. bfloat16 on a GPU, float32 on CPU (CPU is for the tests only).

    The commit that was loaded is kept as model.base_revision (None for a local folder).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not allow_slow:
        refuse_slow_kernels()
    model_name, commit = snapshot(model_name, revision)
    tok = AutoTokenizer.from_pretrained(model_name)
    cfg = AutoConfig.from_pretrained(model_name)
    # Qwen3.5 checkpoints are vision-language models; load them as what they are and feed text only.
    vl = (cfg.architectures or [""])[0].endswith("ForConditionalGeneration")
    cls = AutoModelForImageTextToText if vl else AutoModelForCausalLM
    model = cls.from_pretrained(model_name, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device)
    model.base_revision = commit
    return tok, model, device


def prompt_ids(tok, system, user):
    """The tokens the model has in front of it when it starts to answer.

    Thinking is switched off. Qwen3.5's template then ends the prompt with an empty think block, and the answer
    follows directly. Training targets are appended to exactly these tokens (sft.py), so the model is trained on
    the same prompt it is later scored on.
    """
    text = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   add_generation_prompt=True, enable_thinking=False, tokenize=False)
    return tok(text, add_special_tokens=False).input_ids
