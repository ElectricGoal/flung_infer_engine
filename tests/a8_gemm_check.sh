#!/usr/bin/env bash
# W4A8 GEMM unit check on the trunk shapes (qkv, mlp0, proj, mlp2); last line per shape = fp16 baseline.
set -u
for c in "10752 3584" "19200 3584" "3584 3584" "3584 9600"; do
  set -- $c
  .venv/bin/python tests/make_gemm_case.py out/ga_$1_$2.bin $1 $2 4
done
flock /tmp/flung-gpu.lock bash -c '
for c in 10752_3584 19200_3584 3584_3584 3584_9600; do
  for sp in 1 2 4; do build/test_gemm out/ga_$c.bin $sp 1 1; done
  build/test_gemm out/ga_$c.bin 1 1 0
done'
echo DONE
