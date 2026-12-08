#!/usr/bin/env bash
# Sweep seeds/steps on one prompt: [ENG=engine file] tests/bench.sh IDS_FILE "STEPS..." "SEEDS..." [extra engine args]
# Prints: steps seed n_tokens blocks nfe/block tok/s ms/forward peak_vram max_nucleus
set -e
cd "$(dirname "$0")/.."
ids=$1; steps=$2; seeds=$3; shift 3
for s in $steps; do
  for seed in $seeds; do
    build/flung_engine "${ENG:-out/flung8b.eng}" --steps "$s" --seed "$seed" "$@" < "$ids" 2>/dev/null |
      python3 -c 'import json,sys; r=json.loads(sys.stdin.read()); print(*[r[k] if not isinstance(r[k], float) else round(r[k], 2) for k in ("steps","seed","n_tokens","blocks","nfe_per_block","tok_s","ms_per_forward","peak_vram_mb","max_nucleus")])'
  done
done
