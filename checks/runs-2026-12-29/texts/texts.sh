#!/bin/sh
# Missing-texts test, 2026-12-29: the untuned Qwen3.5 9B on cause_base (law only), texts_cited, texts_cited_rulings, texts_found and texts_unrelated.
#   sh texts.sh <seconds this script may take>
# Read-out without sampling, then settings C, seeds 1 to 3; the five sets take turns, so a cut session loses whole passes evenly.
set -u
DEADLINE=$1
. /workspace/score/lib.sh
. /opt/venv/bin/activate
cd /workspace/repo
export HF_HUB_DISABLE_PROGRESS_BARS=1
SERVER=""
left() { echo $((DEADLINE - ($(date +%s) - START))); }
within() { L=$(left); if [ $L -lt 5 ]; then L=5; fi; timeout $L "$@"; }
alive() { [ -d /proc/$SERVER ] && ! grep -q ') Z' /proc/$SERVER/stat 2>/dev/null; }
stop_it() {
  if [ -z "$SERVER" ]; then return; fi
  kill $SERVER 2>/dev/null
  for i in $(seq 1 30); do if ! alive; then break; fi; sleep 1; done
  kill -9 $SERVER 2>/dev/null; pkill -9 -f "vllm serve" 2>/dev/null; pkill -9 -f "VLLM::" 2>/dev/null; SERVER=""
  for i in $(seq 1 30); do
    if [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)" -lt 3000 ]; then return; fi; sleep 1
  done
  stage "GPU memory still in use: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
}
finish() { stop_it; echo SESSION_END; }
trap finish EXIT
get() { for TRY in 1 2 3; do python -c "import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2], ignore_patterns=['checkpoint-evaluations/*', 'evaluations/*', '*.csv', '*.png']))" "$1" "$2" 2>> $OUT/downloads.log > $OUT/got_${1##*/} && break; sleep 10; done; tail -n 1 $OUT/got_${1##*/}; }
serve_it() {  # serve_it <folder> <log name> <flags>: vLLM on 127.0.0.1 only
  F=$1; N=$2; shift 2
  /opt/vllm/bin/vllm serve "$F" --served-model-name model --host 127.0.0.1 --port 8000 "$@" > $OUT/vllm_$N.log 2>&1 &
  SERVER=$!
  UNTIL=$(($(date +%s) + 600))
  while [ $(date +%s) -lt $UNTIL ] && [ $(left) -gt 60 ] && alive; do
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" 2>/dev/null; then stage "serving $N"; return 0; fi
    sleep 5
  done
  stage "vllm did not come up for $N: $(grep -a "Error" $OUT/vllm_$N.log | tail -n 1 | cut -c 1-300)"; stop_it; return 1
}
ask() {  # ask <folder> <name> <prompts file without .jsonl> <run> <generate.py flags>
  F=$1; N=$2; P=$3; R=$4; shift 4
  if [ $(left) -lt 200 ]; then stage "$R $N not run: $(left) s left"; return; fi
  T0=$(date +%s)
  within python train/generate.py --endpoint http://127.0.0.1:8000/v1 --model "$F" --name $N --prompts $S/$P.jsonl --run $R --results-dir $OUT/results "$@" > $OUT/ask.log 2>&1
  G=$OUT/results/$R/$N.jsonl
  if [ -f $G ]; then stage "$R $N: $(($(date +%s) - T0)) s, $(python $S/canary.py $G $(wc -l < $S/$P.jsonl) | head -n 1)"; else stage "$R $N gave no rows: $(tail -n 1 $OUT/ask.log | cut -c 1-300)"; fi
  # A request that vLLM drops and restarts is read again as one block; Mimir would then take its own answer for part of the question.
  X=$(python -c "import urllib.request; print(sum(float(l.split()[-1]) for l in urllib.request.urlopen('http://127.0.0.1:8000/metrics', timeout=30).read().decode().splitlines() if l.startswith('vllm:num_preemptions_total')))" 2>/dev/null)
  if [ "$X" != 0.0 ]; then stage "$R $N: requests dropped and restarted since this server came up: ${X:-unknown} (a Mimir file with any is not scored)"; fi
}
three() { for K in 1 2 3; do ask "$1" $2 $3 $4-s$K --max-new-tokens 4000 --temperature 0.7 --top-p 0.8 --top-k 20 --seed $K --batch 128; done; }  # settings C
read_out() {  # read_out <python> <folder> <name> <set=file pairs>
  PY=$1; F=$2; N=$3; shift 3
  if [ $(left) -lt 200 ]; then stage "$N not read out: $(left) s left"; return; fi
  within $PY $S/readout.py --model "$F" --allow-slow --prompts "$@" --out $OUT/readout/$N > $OUT/readout_$N.log 2>&1
  stage "read-out $N: $(grep -a "READ \|Error" $OUT/readout_$N.log | tail -n 1 | cut -c 1-200)"
}

stage "commit $(git log --oneline -1 | cut -c 1-60), deadline $DEADLINE s"
for F in cause_base texts_cited texts_cited_rulings texts_found texts_unrelated; do stage "$F $(wc -l < $S/$F.jsonl) rows $(sha256sum $S/$F.jsonl | cut -c 1-16)"; done
install_vllm &
INST=$!
QWEN=$(get $MODEL $REV)
stage "9B folder: ${QWEN:-NOT DOWNLOADED}"
within python $S/readout.py --model $MODEL --revision $REV --prompts base=$S/cause_base.jsonl cited=$S/texts_cited.jsonl cited_rulings=$S/texts_cited_rulings.jsonl found=$S/texts_found.jsonl unrelated=$S/texts_unrelated.jsonl --out $OUT/readout/qwen3.5-9b > $OUT/readout_qwen.log 2>&1
stage "read-out qwen3.5-9b: $(grep -a "READ \|Error" $OUT/readout_qwen.log | tail -n 1 | cut -c 1-200)"
wait $INST; tail -n 1 $OUT/vllm_install.log
if [ -d "$QWEN" ] && serve_it "$QWEN" qwen3.5-9b --language-model-only --max-model-len 32768; then
  for K in 1 2 3; do
    for T in cause_base texts_cited texts_cited_rulings texts_found texts_unrelated; do ask "$QWEN" qwen3.5-9b $T $T-s$K --max-new-tokens 4000 --temperature 0.7 --top-p 0.8 --top-k 20 --seed $K --batch 128; done
  done
fi
stop_it
stage "done, $(left) s left"
