#!/usr/bin/env bash
# Parity vs a Golden run: tests/replay_golden.sh RUN (e.g. natalia_s64) [engine file]
set -e
cd "$(dirname "$0")/.."
run=$1; eng=${2:-out/flung8b.eng}; shift; shift || true; o=out/$run
[ -f $o/force.raw ] || .venv/bin/python tools/golden_to_raw.py golden/$run $o
steps=$(python3 -c "import json;print(json.load(open('$o/meta.json'))['steps'])")
maxnew=$(python3 -c "import json;print(json.load(open('$o/meta.json'))['max_new'])")
E="build/flung_engine $eng --steps $steps --max-new $maxnew $*"
echo "== teacher-forced per-step parity (golden x_in + hint each step)"
FLUNG_DUMP=$o/h_b0s0.bin FLUNG_DUMP_AT=b0s0 $E --force $o/force.raw --step-dump $o/steps_forced.bin < $o/ids.txt > $o/forced.json 2>/dev/null
.venv/bin/python tests/compare_golden.py steps golden/$run $o/steps_forced.bin 2>&1 | grep -v Warn
echo "== per-layer, denoise block 0 step 0"
.venv/bin/python tests/compare_golden.py hidden golden/$run/hidden_denoise_b0s0.safetensors $o/h_b0s0.bin 128 2>&1 | grep -v Warn
echo "== per-layer, last prefill chunk"
n=$(python3 -c "import json;m=json.load(open('$o/meta.json'));print(m['n_prompt'] - ((m['n_prompt'] - (128 - m['pad']) % 128) // 128 * 128 if m['n_prompt'] > (128 - m['pad']) % 128 else 0))")
FLUNG_DUMP=$o/h_lp.bin FLUNG_DUMP_AT=lastprefill $E --max-new 1 < $o/ids.txt > /dev/null 2>&1
.venv/bin/python tests/compare_golden.py hidden golden/$run/hidden_clean_lastprefill.safetensors $o/h_lp.bin $n 2>&1 | grep -v Warn
echo "== free replay with golden noise"
$E --noise $o/noise.raw --step-dump $o/steps_free.bin < $o/ids.txt 2>$o/free.err | python3 -c 'import json,sys; r=json.loads(sys.stdin.read()); print("engine nfe/block", r["nfe_per_block"], "blocks", r["blocks"], "n_tokens", r["n_tokens"])'
grep -h error $o/free.err || true
python3 -c "import json;print('golden nfe/block', json.load(open('$o/meta.json'))['nfe_per_block'])"
.venv/bin/python tests/compare_golden.py steps golden/$run $o/steps_free.bin 2>&1 | grep -v Warn | tail -3
