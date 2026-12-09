#!/usr/bin/env bash
# HumanEval lab-gap study (2026-12-09): main build (W4A8 default), gptq engine, HE-164 x 3 seeds s64,
# one harness change per run vs the unchanged harness. Each batch holds /tmp/flung-gpu.lock <= 4 min; resumable.
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/bin/python
BIN=$(realpath bin/flung_engine.d3ec2133)
GPTQ=$(realpath ../out/flung8b_gptq.eng)
LOG=results/gap_queue.log
for style in ours raw evalplus; do
  $PY engine_eval.py --bin $BIN --engine $GPTQ --task humaneval --he-all --steps 64 --he-prompt $style \
    --tag main_he_$style >> $LOG 2>&1
done
echo GAP_QUEUE_DONE >> $LOG
