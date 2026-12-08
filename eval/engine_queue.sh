#!/usr/bin/env bash
# Engine eval queue. Each batch takes the GPU lock for <= 4 min; resumable.
# Configs: (a) GPTQ s64, (c) GPTQ s32, (b) GPTQ s64 --a8. GSM8K for all first, then HumanEval-164.
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/bin/python
ENG=$(realpath ../out/flung8b_gptq.eng)
E="$PY engine_eval.py --engine $ENG"
for task in gsm8k humaneval; do
  HE=$([ $task = humaneval ] && echo --he-all || true)
  $E --task $task $HE --steps 64 --tag gptq >> results/engine_queue.log 2>&1
  $E --task $task $HE --steps 32 --tag gptq >> results/engine_queue.log 2>&1
  $E --task $task $HE --steps 64 --tag gptq_a8 --engine-args "--a8" >> results/engine_queue.log 2>&1
done
echo ENGINE_QUEUE_DONE >> results/engine_queue.log
