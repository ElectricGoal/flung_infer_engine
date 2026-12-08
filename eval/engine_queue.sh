#!/usr/bin/env bash
# Engine eval queue. Each batch takes the GPU lock for <= 4 min; resumable (finished items skipped).
# (a) GPTQ s64, (c) GPTQ s32, (b) GPTQ s64 --a8: GSM8K-200 first, then HumanEval-164; HumanEval GPTQ s64
# stable-stop 6 right after (a); finally HumanEval s64 on the newest mixed-recipe engine.
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/bin/python
ENG=$(realpath ../out/flung8b_gptq.eng)
E="$PY engine_eval.py --engine $ENG"
LOG=results/engine_queue.log
$E --task gsm8k --steps 64 --tag gptq >> $LOG 2>&1
$E --task gsm8k --steps 32 --tag gptq >> $LOG 2>&1
$E --task gsm8k --steps 64 --tag gptq_a8 --engine-args "--a8" >> $LOG 2>&1
$E --task humaneval --he-all --steps 64 --tag gptq >> $LOG 2>&1
$E --task humaneval --he-all --steps 64 --stable-stop 6 --tag gptq_ss6 >> $LOG 2>&1
$E --task humaneval --he-all --steps 32 --tag gptq >> $LOG 2>&1
$E --task humaneval --he-all --steps 64 --tag gptq_a8 --engine-args "--a8" >> $LOG 2>&1
MIX=$(ls -t ../out/flung8b_mix*.eng ../out/*qkv*.eng 2>/dev/null | head -1)
echo "recipe engine: $MIX" >> $LOG
$PY engine_eval.py --engine "$(realpath "$MIX")" --task humaneval --he-all --steps 64 \
  --tag "$(basename "$MIX" .eng | sed 's/flung8b_//')" >> $LOG 2>&1
echo ENGINE_QUEUE_DONE >> $LOG
