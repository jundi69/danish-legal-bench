"""Write a tuned model as an ordinary checkpoint: the base model with a LoRA adapter folded into its weights.

    python train/merge.py --model Qwen/Qwen3.5-9B --revision <commit> --adapter train/runs/<run>/adapter-pass3.safetensors --out /workspace/merged/<run>

A serving engine (vLLM) loads the folder like any model. merged.json in the folder records the base model, its
commit and the adapter's hash; generate.py --endpoint copies them into every result row.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import git_commit, load, sha256, snapshot  # noqa: E402
from lora import load_lora, merge_lora  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-slow", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok, model, _ = load(a.model, a.allow_slow, a.revision)
    lora = load_lora(model, a.adapter)
    layers = merge_lora(model)
    # Everything that is not weights (chat template, image settings) comes from the base model's folder unchanged.
    for f in Path(snapshot(a.model, a.revision)[0]).iterdir():
        if f.is_file() and not f.name.startswith("model"):
            shutil.copy(f, out / f.name)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    record = {"base_model": a.model, "base_revision": model.base_revision, "adapter": a.adapter,
              "adapter_sha256": sha256(a.adapter), "lora": lora, "merged_layers": layers, "merge_commit": git_commit()}
    (out / "merged.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"merged {layers} layers -> {out}")


if __name__ == "__main__":
    main()
