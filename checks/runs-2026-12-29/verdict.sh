#!/bin/sh
# Verdict-only training, planned 2026-12-27: can the 9B learn the decision itself from every labelled ruling?
#   sh verdict.sh <seconds this script may take>
# Two adapters at about equal compute, trained on the answer line alone ("Svar: Ja" / "Svar: Nej") after the prompt:
#   vetted  1,395 questions from 2015-2024 with law text, three passes
#   pool    3,871 questions from 2006-2024 with plain answers, shuffled, one pass; 1,995 of them
#           without law text. An adapter is saved only at the end of a pass, so this arm gets the larger time reserve.
# After each pass the adapter is kept. Each is then read out on the 358 scoring questions and 220 older ones without sampling
# (readout.py: Ja against Nej after a forced "Svar:"), beside the untuned model. Design and read rule: claims ledger,
# 2026-12-27. No test question is on this machine and no training question comes from a ruling in the scoring set.
set -u
DEADLINE=$1
. /workspace/score/lib.sh
. /opt/venv/bin/activate
cd /workspace/repo
left() { echo $((DEADLINE - ($(date +%s) - START))); }
finish() { echo SESSION_END; }
trap finish EXIT
stage "commit $(git log --oneline -1 | cut -c 1-60), sft.py $(sha256sum train/sft.py | cut -c 1-16), readout.py $(sha256sum $S/readout.py | cut -c 1-16), deadline $DEADLINE s"
for F in verdict_train_vetted.jsonl verdict_train_pool.jsonl verdict_val.jsonl verdict_score_prompts.jsonl verdict_old_prompts.jsonl; do stage "$F $(wc -l < $S/$F) rows $(sha256sum $S/$F | cut -c 1-16)"; done

read_out() {  # read_out <name> [adapter]: 358 + 220 prompts, one forward pass each
  if [ $(left) -lt 200 ]; then stage "$1 not read: $(left) s left"; return; fi
  if [ -n "${2:-}" ]; then
    if [ ! -f "$2" ]; then stage "$1 not read: no adapter at $2"; return; fi
    python $S/readout.py --model $MODEL --revision $REV --adapter $2 --skip-base --name $1 --prompts score=$S/verdict_score_prompts.jsonl old=$S/verdict_old_prompts.jsonl --out $OUT/readout 2>&1 | grep -a "READ\|Error" | tail -n 2 | tee -a $OUT/stages.txt
  else
    python $S/readout.py --model $MODEL --revision $REV --prompts score=$S/verdict_score_prompts.jsonl old=$S/verdict_old_prompts.jsonl --out $OUT/readout 2>&1 | grep -a "READ\|Error" | tail -n 2 | tee -a $OUT/stages.txt
  fi
  stage "read $1"
}
train() {  # train <name> <rows file> <seconds to keep for what follows> <passes>: stopped by the clock, so finished passes can still be read
  L=$(($(left) - $3))
  if [ $L -lt 300 ]; then stage "$1 not trained: $(left) s left"; return; fi
  timeout $L python train/sft.py --model $MODEL --revision $REV --train $S/$2 --val $S/verdict_val.jsonl --out $OUT/runs/$1 --seed 0 --passes $4 --answer-only --weight-answers > $OUT/train_$1.log 2>&1
  stage "trained $1 (exit $?): $(grep -a "done:" $OUT/train_$1.log | tr '\n' ' ' | cut -c 1-400)"
}

read_out untuned
train vetted verdict_train_vetted.jsonl 5400 3
for P in 3 2 1; do read_out vetted-pass$P $OUT/runs/vetted/adapter-pass$P.safetensors; done
train pool verdict_train_pool.jsonl 400 1
read_out pool-pass1 $OUT/runs/pool/adapter-pass1.safetensors
stage "done, $(left) s left"
