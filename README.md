# flung_infer_engine

Project site: https://electricgoal.github.io/flung_infer_engine/

Minimal C++/CUDA inference engine for `black-forest-labs/flung-8b` (semi-autoregressive flow LM) on an
RTX 4060 Laptop (8 GB, sm_89). No PyTorch at inference; Python only for the offline converter and the
tokenizer front end. Design notes: `PLAN.md` (incl. "Engine weight format"), `SAMPLER_NOTES.md`.
Measured numbers: `RESULTS.md`.

## Layout
- `tools/convert.py`: bf16 safetensors -> `out/flung8b.eng` (W4 g128 trunk, W8 head and input proj, fp16
  normalized embed, precomputed modulation tables per (steps, step)). `tools/check_convert.py` checks it.
- `src/`: runtime. `gemm.cu` (quantized tensor-core GEMM at M=128), `attn.cu` (flash attention, fp16 or
  fp8 KV), `ops.cu` (adaLN/LN, QK-RMSNorm+RoPE, SwiGLU, residual gates), `sampler.cu` (Philox noise, SDE
  backtrack, sparse top-p clean estimate with dense fallback), `engine.cu` (load, forward as CUDA graphs,
  the `generation_flung.py` loop), `main.cpp` (binary `flung_engine`).
- `tools/flung`: CLI (Qwen3 chat template via `tokenizers` + jinja2, as `render()`).
- `tests/`: GEMM unit test, kernel parity vs an fp32 CPU reference, golden replay vs the bf16 dumps,
  benchmark and profiling helpers.

## Build and run (on the laptop, from ~/Workspace/flung_infer_engine)
```sh
export PATH=~/Workspace/relay/toolchain/env/bin:$PATH        # nvcc 13.5, cmake, ninja
cmake -S . -B build -G Ninja && ninja -C build
.venv/bin/python tools/convert.py models/flung-8b out/flung8b.eng --gptq golden/quant/gptq  # ~5-10 min, 4.6 GB; omit --gptq for RTN
.venv/bin/python tools/check_convert.py models/flung-8b out/flung8b.eng # lossless-part checks
.venv/bin/python tools/flung "What is the capital of France?"            # steps 64, seed 1973
.venv/bin/python tools/flung "..." --steps 32                            # faster, same quality per the lab
```
The default is W4A8: trunk qkv/proj/mlp0 run with per-token int8 activations, ~25-30% faster per forward and
~40% more tok/s on the task eval at equal quality (see RESULTS.md). `--no-a8` (alias `--a16`) goes back to
fp16 activations; `--a8` is still accepted and does nothing.
`--kv-fp8` halves KV memory, giving ~9.8k context in 7.3 GB instead of ~4.7k.
`tools/flung` passes these flags through. It prints the reply and a stats line (tok/s, forwards/block, ms/forward, peak VRAM).
Raw engine: `build/flung_engine out/flung8b.eng [--steps 64|32] [--seed N] [--max-new N] [--ctx N]
[--acc32] [--kv-fp8] [--no-a8] < ids.txt` (one prompt of token ids per line, JSON result per line).

From the Mac repo: `FLUNG_HOST=user@host ./sync.sh 'ninja -C build'` rsyncs (excluding models/, golden/, eval/, env/, .venv/)
and runs a command on the laptop (`FLUNG_HOST` is required; optional `FLUNG_REMOTE_PATH` sets the remote `PATH`).

## Tests
```sh
.venv/bin/python tests/make_gemm_case.py out/g4.bin 3584 3584 4 && build/test_gemm out/g4.bin 4 1
FLUNG_DUMP=out/dump.bin build/flung_engine out/flung8b.eng --max-new 1 < ids.txt   # per-layer dump
.venv/bin/python tests/parity_layers.py models/flung-8b out/flung8b.eng out/dump.bin "$(cat ids.txt)"
tests/replay_golden.sh natalia_s64 [engine file] [engine args]  # vs golden/<run> (teacher-forced + free)
FLUNG_PROFILE=1 build/flung_engine out/flung8b.eng < ids.txt   # per-op ms per forward
tests/a8_gemm_check.sh                                         # W4A8 GEMM vs reference + speed
tests/long_context.sh 150 [--no-a8|--kv-fp8]                      # needle in a ~3.8k-token prompt
```
The test scripts pass extra args to `flung_engine`, so they run W4A8 unless given `--no-a8`.
GPU jobs on the shared laptop run under `flock /tmp/flung-gpu.lock`.

## Pinned versions
nvcc 13.5 (CUDA UMD 13.5, driver 620.85.02), torch 2.15.0+cu132 / tokenizers 0.23.3 / jinja2 3.1.6 in
`.venv` (Python 3.14), model sha256 `44328d16...a43e`, default seed 1973.
