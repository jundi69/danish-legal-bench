#!/bin/sh
# Frozen-model probe, 2026-12-27: the untuned 9B's inner states on the rules-track prompts of the 358 scoring
# questions and the labelled training questions outside them. No vLLM, no sampling, no training.
#   sh probe_states.sh <seconds the reading may take>
# Design and read rule: claims ledger, 2026-12-27. No test question is on this machine.
set -u
. /workspace/score/lib.sh
. /opt/venv/bin/activate
cd /workspace/repo
stage "prompts $(wc -l < $S/probe_prompts.jsonl) $(sha256sum $S/probe_prompts.jsonl | cut -c 1-16), probe_states.py $(sha256sum $S/probe_states.py | cut -c 1-16), reading may take $1 s"
python -u $S/probe_states.py --model $MODEL --revision $REV --prompts $S/probe_prompts.jsonl --out $OUT/probe --seconds $1 2>&1 | tee $OUT/probe.log | grep --line-buffered -v "it/s\|%|"
stage "$(grep -a "PROBE_OK\|Error" $OUT/probe.log | tail -n 1 | cut -c 1-300)"
echo SESSION_END
