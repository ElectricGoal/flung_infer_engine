#!/usr/bin/env bash
# Quant-study pipeline on the laptop. Each GPU job takes the shared lock separately so the engine
# can interleave. Run: systemd-run --user --unit=study bash ref/queue_study.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../.venv/bin/python
L="flock /tmp/flung-gpu.lock"
LOG=../golden/quant/queue.log
mkdir -p ../golden/quant
$L $PY test_stream.py >>$LOG 2>&1
$L $PY golden.py --set calib --out ../golden/calib --steps 32 --max-new-tokens 256 >>$LOG 2>&1
[ -f ../golden/quant/awq.safetensors ] || $L $PY study.py calib --golden ../golden >>$LOG 2>&1
$L $PY study.py sweep --golden ../golden --runs ${RUNS:-gsm8k0_s32,humaneval0_s32,chat0_s64} >>$LOG 2>&1
echo QUEUE_DONE >>$LOG
