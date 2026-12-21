"""Shared by sft.py and generate.py, so that training and scoring load the model and build the prompt the same way."""
import hashlib
import json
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


def load(model_name, allow_slow=False):
    """Tokenizer and model. bfloat16 on a GPU, float32 on CPU (CPU is for the tests only)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Without these two packages Transformers runs Qwen3.5's linear-attention layers (24 of 32) on a slow reference
    # implementation. That is correct but wastes paid GPU time, so a GPU run stops here unless told otherwise.
    if device == "cuda" and not allow_slow and not (is_flash_linear_attention_available() and is_causal_conv1d_available()):
        raise RuntimeError("flash-linear-attention and causal-conv1d are not both installed; install them or pass --allow-slow")
    tok = AutoTokenizer.from_pretrained(model_name)
    cfg = AutoConfig.from_pretrained(model_name)
    # Qwen3.5 checkpoints are vision-language models; load them as what they are and feed text only.
    vl = (cfg.architectures or [""])[0].endswith("ForConditionalGeneration")
    cls = AutoModelForImageTextToText if vl else AutoModelForCausalLM
    model = cls.from_pretrained(model_name, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device)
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
