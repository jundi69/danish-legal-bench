"""LoRA (Hu et al., 2021), written out: a frozen linear layer plus a trainable low-rank update.

    y = W x + (alpha / rank) * B A x        A: rank x in, random.  B: out x rank, zeros.

B starts at zero, so a freshly adapted model computes exactly what the base model does. The adapter weights are
kept in float32 while the base model runs in bfloat16, because Adam's small steps round away in bfloat16.

Which layers get an adapter is ported, not our finding: "LoRA Without Regret" (Schulman et al., Thinking Machines,
2025) reports that adapting the MLP layers as well as attention is what lets LoRA match full fine-tuning.
"""
import json

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

# Every large linear layer of a Qwen3.5 decoder block: full attention (q/k/v/o), the linear-attention layers
# (in_proj_qkv, in_proj_z, out_proj) and the MLP (gate/up/down).
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
           "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)

    def forward(self, x):
        update = F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
        return self.base(x) + update * self.scale


def add_lora(model, rank, alpha, targets=TARGETS):
    """Wrap the targeted linear layers of the text decoder in place. Returns the names of the wrapped layers."""
    names = [n for n, m in model.named_modules()
             if isinstance(m, nn.Linear) and n.rpartition(".")[2] in targets and ".layers." in n and "visual" not in n]
    for n in names:
        parent, _, leaf = n.rpartition(".")
        parent = model.get_submodule(parent)
        setattr(parent, leaf, LoRALinear(getattr(parent, leaf), rank, alpha))
    return names


def merge_lora(model):
    """Fold every adapter into its layer and put the plain layer back: W <- W + (alpha / rank) * B A.

    A serving engine can then load the tuned model as an ordinary checkpoint, and a step no longer passes through
    one extra wrapper per layer. The sum is made in float32 and stored in the layer's own number format. In
    bfloat16 that rounds each weight to about 3 significant digits, so the merged model is close to the wrapped
    one, not identical: compare their scores on real prompts before trusting a merged checkpoint.
    Returns the number of layers merged.
    """
    wrapped = [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    with torch.no_grad():
        for n, m in wrapped:
            w = m.base.weight
            w.copy_((w.float() + m.scale * (m.B.float() @ m.A.float())).to(w.dtype))
            parent, _, leaf = n.rpartition(".")
            setattr(model.get_submodule(parent), leaf, m.base)
    return len(wrapped)


def lora_state(model):
    return {f"{n}.{k}": getattr(m, k).detach().cpu().contiguous()
            for n, m in model.named_modules() if isinstance(m, LoRALinear) for k in ("A", "B")}


def save_lora(model, path, rank, alpha, targets=TARGETS):
    save_file(lora_state(model), str(path), metadata={"lora": json.dumps({"rank": rank, "alpha": alpha, "targets": list(targets)})})


def load_lora(model, path):
    """Add adapters to a base model as the file describes them and load their weights. Returns the settings."""
    with safe_open(str(path), framework="pt") as f:
        cfg = json.loads(f.metadata()["lora"])
        saved = {k: f.get_tensor(k) for k in f.keys()}
    add_lora(model, cfg["rank"], cfg["alpha"], tuple(cfg["targets"]))
    own = {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    expected = {f"{n}.{k}" for n in own for k in ("A", "B")}
    if expected != set(saved):
        raise ValueError(f"adapter does not fit this model: {len(expected ^ set(saved))} layer weights differ")
    with torch.no_grad():
        for n, m in own.items():
            m.A.copy_(saved[f"{n}.A"])
            m.B.copy_(saved[f"{n}.B"])
    return cfg
