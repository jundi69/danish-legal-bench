#!/usr/bin/env bash
# Answer every item with DFM-Mimir-v1.5-Micro on one rented Linux GPU. Run from the repo root, inside tmux:
#     bash tools/pod_mimir.sh
# Needs no secrets: the Mimir runtime, the Transformers base and the model are public downloads. Everything is pinned:
#   - schneiderkamplab/Mimir at MIMIR_SHA, whose tools/bootstrap_forks.py checks out Transformers at its pinned base
#     and applies DFM's checksummed patches/transformers.patch (the Mimir2 architecture with PrefixLM);
#   - the model at its Hugging Face revision.
# Only Micro is a Mimir2 checkpoint; DFM's other Mimir releases are HrmTextForCausalLM and need HRM-Text's runtime.
set -euo pipefail
MIMIR_SHA=df0d21f7a5a47514a2a0145aaf43fccdb4fd2519
MODEL=DFM-Mimir-v1.5-Micro
MODEL_REV=8a6ff8b0d786be9b65370191090709411bde5d33
RUN="${RUN:-v0-2026-12-17}"
PROMPTS=prompts/prompts_p1.jsonl
W=.pod   # all downloads go here; ignored by git

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$W"
[ -d "$W/Mimir" ] || git clone -q https://github.com/schneiderkamplab/Mimir.git "$W/Mimir"
git -C "$W/Mimir" checkout -q --detach "$MIMIR_SHA"
[ -d "$W/deps/transformers" ] || python3 "$W/Mimir/tools/bootstrap_forks.py" "$W/deps" --name transformers
[ -d "$W/venv" ] || uv venv -q -p 3.13 "$W/venv"
. "$W/venv/bin/activate"
uv pip install -q torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -q -e "$W/deps/transformers" huggingface_hub safetensors tokenizers jinja2
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
hf download "danish-foundation-models/$MODEL" --revision "$MODEL_REV" --local-dir "$W/models/$MODEL" --exclude "checkpoint-evaluations/*"
python tools/run_mimir.py --model "$W/models/$MODEL" --name "danish-foundation-models/$MODEL@${MODEL_REV:0:7}" \
    --prompts "$PROMPTS" --run "$RUN" 2>&1 | tee -a "$W/$MODEL.log"
