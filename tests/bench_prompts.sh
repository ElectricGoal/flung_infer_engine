#!/usr/bin/env bash
# Speed over the golden prompts with the engine RNG: tests/bench_prompts.sh "STEPS..." [engine args]
set -e
cd "$(dirname "$0")/.."
for run in gsm8k0 humaneval0 chat0 natalia; do
  [ -f out/${run}_s64/ids.txt ] || .venv/bin/python tools/golden_to_raw.py golden/${run}_s64 out/${run}_s64 >/dev/null 2>&1
done
steps=$1; shift
for s in $steps; do
  for run in gsm8k0 humaneval0 chat0 natalia; do
    printf "%-10s " $run
    tests/bench.sh out/${run}_s64/ids.txt "$s" 1973 --max-new 1024 "$@"
  done
done
