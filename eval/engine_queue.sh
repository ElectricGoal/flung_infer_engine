#!/usr/bin/env bash
# Engine eval queue. Frozen binary (commit 0a205fd); each batch holds the GPU lock <= 4 min; resumable.
# Order (coordinator 20:2x): HumanEval-164 s64 for gptq, gptq_ss6, qp_kvfp8, pd_kvfp8; GSM8K s64 on the
# HumanEval winner, then the other mixed engine; resume gptq GSM8K s64; then gptq s32 and --a8 (GSM8K, HumanEval).
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/bin/python
BIN=$(realpath bin/flung_engine.d875be46)
GPTQ=$(realpath ../out/flung8b_gptq.eng); QP=$(realpath ../out/flung8b_qp.eng); PD=$(realpath ../out/flung8b_pd.eng)
LOG=results/engine_queue.log
run() { $PY engine_eval.py --bin $BIN "$@" >> $LOG 2>&1; }
run --engine $GPTQ --task humaneval --he-all --steps 64 --tag gptq
run --engine $GPTQ --task humaneval --he-all --steps 64 --stable-stop 6 --tag gptq_ss6
# harness ceiling: W8 trunk (near-exact control). ctx 1024 = 4 prompt blocks (max prompt 419) + 4 reply blocks.
run --engine $(realpath ../out/flung8b_w8.eng) --engine-args="--kv-fp8" --ctx 1024 --max-new 512 \
  --task humaneval --he-all --steps 64 --tag w8_ceiling
run --engine $QP --engine-args="--kv-fp8" --task humaneval --he-all --steps 64 --tag qp_kvfp8
run --engine $PD --engine-args="--kv-fp8" --task humaneval --he-all --steps 64 --tag pd_kvfp8
WIN=$($PY compare.py --winner gptq gptq_ss6 qp_kvfp8 pd_kvfp8 2>/dev/null)
echo "humaneval winner: $WIN" >> $LOG
for t in $WIN qp_kvfp8 pd_kvfp8; do
  case $t in
    qp_kvfp8) run --engine $QP --engine-args="--kv-fp8" --task gsm8k --steps 64 --tag qp_kvfp8 ;;
    pd_kvfp8) run --engine $PD --engine-args="--kv-fp8" --task gsm8k --steps 64 --tag pd_kvfp8 ;;
    gptq_ss6) run --engine $GPTQ --task gsm8k --steps 64 --stable-stop 6 --tag gptq_ss6 ;;
    gptq) ;;
  esac
done
run --engine $GPTQ --task gsm8k --steps 64 --tag gptq
run --engine $GPTQ --task gsm8k --steps 32 --tag gptq
run --engine $GPTQ --engine-args="--a8" --task gsm8k --steps 64 --tag gptq_a8
run --engine $GPTQ --task humaneval --he-all --steps 32 --tag gptq
run --engine $GPTQ --engine-args="--a8" --task humaneval --he-all --steps 64 --tag gptq_a8
echo ENGINE_QUEUE_DONE >> $LOG
