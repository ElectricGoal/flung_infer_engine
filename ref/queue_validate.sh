#!/usr/bin/env bash
# Only the two type-based recipe validation units (per-block units dropped: noise-level signal).
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for c in "gptq_w8_qkv+proj_all" "gptq_w8_proj_all+down_L18-33"; do
  grep -q "\"config\": \"$c\"" ../golden/quant/layers.jsonl || flock /tmp/flung-gpu.lock ../.venv/bin/python study.py layers \
    --golden ../golden --runs gsm8k0_s32,humaneval0_s32,chat0_s64,natalia_s64 --configs "$c" >> ../golden/quant/queue.log 2>&1
done
echo VALIDATE_DONE >> ../golden/quant/queue.log
