#!/usr/bin/env bash
# Quant-study pipeline on the laptop. The GPU lock is held per unit (one process = one config over
# the replay runs, ~1 min) and released in between so the engine can interleave.
# Run: systemd-run --user --unit=study bash ref/queue_study.sh   (resumable: finished units are skipped)
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../.venv/bin/python
L="flock /tmp/flung-gpu.lock"
Q=../golden/quant
LOG=$Q/queue.log
mkdir -p $Q
RUNS=${RUNS:-gsm8k0_s32,humaneval0_s32,chat0_s64,natalia_s64}
LAYER_RUNS=${LAYER_RUNS:-gsm8k0_s32,humaneval0_s32,chat0_s64,natalia_s64}
done_unit() { [ -f "$1" ] && grep -q "\"config\": \"$2\"" "$1"; }

[ -f $Q/awq.safetensors ] || $L $PY study.py calib --golden ../golden >>$LOG 2>&1
[ -f $Q/act_outliers.json ] || $L $PY study.py sweep --golden ../golden --runs $RUNS --configs act_stats >>$LOG 2>&1
for c in $($PY -c "import study; print(' '.join(n for n, _ in study.SWEEP))"); do
  done_unit $Q/study.jsonl $c || $L $PY study.py sweep --golden ../golden --runs $RUNS --configs $c >>$LOG 2>&1
done
[ -f $Q/matrix_error_proxy.json ] || $L $PY study.py layers --golden ../golden --runs $LAYER_RUNS --configs proxy >>$LOG 2>&1
for c in $($PY -c "import study; print(' '.join(n for n, _ in study.LAYER_CONFIGS))"); do
  done_unit $Q/layers.jsonl $c || $L $PY study.py layers --golden ../golden --runs $LAYER_RUNS --configs $c >>$LOG 2>&1
done
echo QUEUE_DONE >>$LOG
