#!/bin/sh
# Repeat of the verdict-only training, planned 2026-12-30: does the average of several trained versions rank the questions better?
#   sh repeat.sh <seconds this script may take>
# Four new adapters, new seeds, two recipes in turn, so a cut session leaves whole pairs:
#   vetted  1,395 questions from 2015-2024 with law text, TWO passes (the third pass of 29 December overfitted)
#   pool    2006-2024, plain answers, one pass; no ruling of a fresh question
# Each is read on three sets without sampling: 256 fresh questions, the 358 and the 220. Rule: claims ledger, 2026-12-30.
# No test question is on this machine.
set -u
DEADLINE=$1
. /workspace/score/lib.sh
. /opt/venv/bin/activate
cd /workspace/repo
left() { echo $((DEADLINE - ($(date +%s) - START))); }
finish() { echo SESSION_END; }
trap finish EXIT
stage "commit $(git log --oneline -1 | cut -c 1-60), sft.py $(sha256sum train/sft.py | cut -c 1-16), readout.py $(sha256sum $S/readout.py | cut -c 1-16), deadline $DEADLINE s"
SETS="fresh=$S/repeat_fresh_prompts.jsonl score=$S/verdict_score_prompts.jsonl old=$S/verdict_old_prompts.jsonl"
for F in repeat_vetted.jsonl repeat_pool.jsonl verdict_val.jsonl repeat_fresh_prompts.jsonl verdict_score_prompts.jsonl verdict_old_prompts.jsonl; do stage "$F $(wc -l < $S/$F) rows $(sha256sum $S/$F | cut -c 1-16)"; done
read_out() {  # read_out <name> [adapter]
  if [ $(left) -lt 340 ]; then stage "$1 not read: $(left) s left"; return; fi
  if [ -n "${2:-}" ]; then
    if [ ! -f "$2" ]; then stage "$1 not read: no adapter at $2"; return; fi
    python $S/readout.py --model $MODEL --revision $REV --adapter $2 --skip-base --name $1 --prompts $SETS --out $OUT/readout 2>&1 | grep -a "READ\|Error" | tail -n 2 | tee -a $OUT/stages.txt
  else
    python $S/readout.py --model $MODEL --revision $REV --prompts $SETS --out $OUT/readout 2>&1 | grep -a "READ\|Error" | tail -n 2 | tee -a $OUT/stages.txt
  fi
  stage "read $1"
}
train() {  # train <name> <rows file> <passes> <seed> <seconds one such training needs>: not started when it cannot finish
  if [ $(left) -lt $(($5 + 360)) ]; then stage "$1 not trained: $(left) s left"; return; fi
  timeout $(($(left) - 350)) python train/sft.py --model $MODEL --revision $REV --train $S/$2 --val $S/verdict_val.jsonl --out $OUT/runs/$1 --seed $4 --passes $3 --answer-only --weight-answers > $OUT/train_$1.log 2>&1
  stage "trained $1 (exit $?): $(grep -a "done:" $OUT/train_$1.log | tr '\n' ' ' | cut -c 1-400)"
}
read_out untuned
for K in 1 2; do
  train vetted-s$K repeat_vetted.jsonl 2 $K 2300; read_out vetted-s$K $OUT/runs/vetted-s$K/adapter-pass2.safetensors
  train pool-s$K repeat_pool.jsonl 1 $K 3300; read_out pool-s$K $OUT/runs/pool-s$K/adapter-pass1.safetensors
done
stage "done, $(left) s left"
