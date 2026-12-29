#!/bin/sh
# One GPU session for the cause tests and the Danish models (planned 2026-12-27, built 2026-12-28).
#   sh danish.sh <seconds this script may take>
# Part 1, cause tests: the untuned Qwen3.5 9B on cause_base, cause_practice, cause_reasoning (358 questions each) and
#   cause_rulings (203; its baseline is the same questions in cause_base). Settings C, seeds 1 to 3.
# Part 2, Danish models on the prompt of cause_base, unchanged. Munin 1.0 (three bases): settings C, seeds 1 to 3, 358
#   questions. Mimir: greedy and 1,024 new tokens, their makers' protocol, on the 346 questions that fit 8,192 tokens;
#   compared on the 232 that fit the 4,096 they were trained on. Mimir runs in vLLM only after vllm_parity.py passes.
# Every model is also read out without sampling (readout.py). Read rules: claims ledger, 2026-12-28. No test question
# is on this machine. One model failing does not stop the others. Micro comes last and is the one that may be dropped.
# A file with fewer rows than questions is not scored: the missing answers would be the long ones.
set -u
DEADLINE=$1
. /workspace/score/lib.sh
. /opt/venv/bin/activate
cd /workspace/repo
export HF_HUB_DISABLE_PROGRESS_BARS=1
SERVER=""
DFM=danish-foundation-models
MODELS="munin-qwen3.5-9B=6473722de94e3dda8eb99a3aeb57a5d2a5a2112c DFM-Mimir-v1.8=f0e2ae975b2b3feaa56db344d4f9d3ce0f30be85 munin-apertus-8b=52a0820be2e8dc11a746644046f64834c67d666d munin-ministral3-8B=d7f8d5308dc2cf3a1f3585140fde90a90b372676 DFM-Mimir-v1.5=af232e3f32b7766372f247a4423982be66ddac80 DFM-Mimir=ec7530776a72a8065f281295a976c40dbba31bf5 DFM-Mimir-v1.8-Mini=e1ed3febf2d4f363f45741efbe9d487e2c0ab885 DFM-Mimir-v1.5-Micro=8a6ff8b0d786be9b65370191090709411bde5d33"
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
for F in cause_base cause_practice cause_reasoning cause_rulings danish_8k danish_4k; do stage "$F $(wc -l < $S/$F.jsonl) rows $(sha256sum $S/$F.jsonl | cut -c 1-16)"; done
for F in readout.py vllm_parity.py run_mimir.py canary.py; do stage "$F $(sha256sum $S/$F | cut -c 1-16)"; done
install_vllm &
INST=$!
QWEN=$(get $MODEL $REV)
stage "9B folder: ${QWEN:-NOT DOWNLOADED, part 1 is skipped}"
(for M in $MODELS; do get $DFM/${M%%=*} ${M#*=} > $OUT/folder_${M%%=*}.tmp; mv $OUT/folder_${M%%=*}.tmp $OUT/folder_${M%%=*}; done) &
(set -e  # Micro's architecture is only in DFM's patched Transformers, as in tools/pod_mimir.sh
  git clone -q https://github.com/schneiderkamplab/Mimir.git /workspace/Mimir
  git -C /workspace/Mimir checkout -q --detach df0d21f7a5a47514a2a0145aaf43fccdb4fd2519
  python3 /workspace/Mimir/tools/bootstrap_forks.py /workspace/deps --name transformers
  wait $INST 2>/dev/null || true
  while [ ! -x /opt/venv/bin/uv ]; do sleep 2; done
  uv venv -q -p 3.13 /opt/mimir
  uv pip install -q --python /opt/mimir/bin/python torch --index-url https://download.pytorch.org/whl/cu128
  uv pip install -q --python /opt/mimir/bin/python -e /workspace/deps/transformers huggingface_hub safetensors tokenizers jinja2
  echo MICRO_ENV_OK) > $OUT/micro_env.log 2>&1 &

# Part 1. The read-out runs with the fast kernels, so it is asked without --allow-slow here.
within python $S/readout.py --model $MODEL --revision $REV --prompts base=$S/cause_base.jsonl practice=$S/cause_practice.jsonl reasoning=$S/cause_reasoning.jsonl rulings=$S/cause_rulings.jsonl --out $OUT/readout/qwen3.5-9b > $OUT/readout_qwen.log 2>&1
stage "read-out qwen3.5-9b: $(grep -a "READ \|Error" $OUT/readout_qwen.log | tail -n 1 | cut -c 1-200)"
wait $INST; tail -n 1 $OUT/vllm_install.log
if [ -d "$QWEN" ] && serve_it "$QWEN" qwen3.5-9b --language-model-only --max-model-len 20000; then
  for T in base practice reasoning rulings; do three "$QWEN" qwen3.5-9b cause_$T cause-$T; done
fi
stop_it

# Part 2.
wait_for() {  # wait_for <model>: its folder, once downloaded
  while [ ! -f $OUT/folder_$1 ] && [ $(left) -gt 300 ]; do sleep 5; done
  D=$(cat $OUT/folder_$1 2>/dev/null)
  [ -n "$D" ] && [ -d "$D" ]
}
slow_mimir() {  # slow_mimir <python> <folder> <name> <seconds>: DFM's recipe in Transformers, six processes, the 232 questions
  mkdir -p $OUT/shards_$3
  SEC=$(($(left) - 60)); if [ $SEC -gt $4 ]; then SEC=$4; fi
  split -n r/6 $S/danish_4k.jsonl $OUT/shards_$3/p_
  T0=$(date +%s); PIDS=""
  for Q in $OUT/shards_$3/p_*; do timeout $SEC $1 $S/run_mimir.py --model "$2" --name $3 --prompts $Q --run r --results-dir $Q.out --max-new-tokens 1024 > $Q.log 2>&1 & PIDS="$PIDS $!"; done
  wait $PIDS
  mkdir -p $OUT/results/danish-greedy; cat $OUT/shards_$3/p_*.out/r/*.jsonl > $OUT/results/danish-greedy/$3.jsonl 2>/dev/null
  stage "danish-greedy (Transformers) $3: $(($(date +%s) - T0)) s, $(python $S/canary.py $OUT/results/danish-greedy/$3.jsonl 232 | head -n 1)"
}
for M in $MODELS; do
  N=${M%%=*}
  if [ $(left) -lt 420 ]; then stage "$N not run: $(left) s left"; continue; fi
  if ! wait_for $N; then stage "$N not downloaded"; continue; fi
  case $N in
  munin-*)
    read_out python "$D" $N base=$S/cause_base.jsonl
    FLAGS="--max-model-len 20000 --tokenizer-mode hf --config-format hf"  # Ministral's folder also holds Mistral's own formats, which vLLM would prefer
    case $N in munin-apertus*) ;; *) FLAGS="$FLAGS --language-model-only";; esac
    if serve_it "$D" $N $FLAGS; then three "$D" $N cause_base danish; fi
    stop_it;;
  DFM-Mimir-v1.5-Micro)
    while ! grep -q MICRO_ENV_OK $OUT/micro_env.log && [ $(left) -gt 600 ] && [ ! -f $OUT/micro_env.failed ]; do sleep 5; if ! pgrep -f "bootstrap_forks|uv pip|uv venv" > /dev/null; then sleep 10; grep -q MICRO_ENV_OK $OUT/micro_env.log || touch $OUT/micro_env.failed; fi; done
    if ! grep -q MICRO_ENV_OK $OUT/micro_env.log; then stage "$N: its Transformers did not install: $(tail -n 1 $OUT/micro_env.log | cut -c 1-200)"; continue; fi
    read_out /opt/mimir/bin/python "$D" $N 8k=$S/danish_8k.jsonl
    slow_mimir /opt/mimir/bin/python "$D" $N 7200;;
  *)
    read_out python "$D" $N 8k=$S/danish_8k.jsonl
    case $N in *Mini) SEQS=40;; *) SEQS=10;; esac  # so many full 8,192-token sequences fit in the cache (0.20 and 0.79 MB a token)
    if serve_it "$D" $N --max-model-len 8192 --max-num-batched-tokens 8192 --max-num-seqs $SEQS --no-enable-prefix-caching --no-enable-chunked-prefill --enforce-eager --hf-overrides '{"max_position_embeddings": 8192}'; then
      if python $S/vllm_parity.py $OUT/readout/$N/untuned.jsonl $S/danish_8k.jsonl "$D" > $OUT/parity_$N.log 2>&1; then
        stage "$N $(tail -n 1 $OUT/parity_$N.log)"
        ask "$D" $N danish_8k danish-greedy --max-new-tokens 1024 --temperature 0 --batch 64
        stop_it
      else
        stage "$N $(tail -n 1 $OUT/parity_$N.log | cut -c 1-300)"
        stop_it; slow_mimir python "$D" $N 900
      fi
    elif [ $(left) -gt 600 ]; then slow_mimir python "$D" $N 900; fi;;
  esac
done
stage "done, $(left) s left"
