# Measured results

All numbers were measured on the owner's laptop: RTX 4060 Laptop 8 GB (sm_89), nvcc 13.5, driver 620.85.02.
Settings: seed 1973, temperature 0.3, top-p 0.9, stable-stop 4.
Defaults unless stated: engine `out/flung8b.eng` (W4 g128 GPTQ trunk, W8 head and input projection), fp16 KV, `--ctx 4096`, and fp16-accumulate GEMMs.
The GPU was shared with the reference jobs, and runs were serialized with `flock /tmp/flung-gpu.lock`.

## Converter (step 1)
- The engine file is 4.61 GB. The lossless parts check exact: schedule, modulation tables (to fp16), and embed (`tools/check_convert.py`).
- Block 0 through the precomputed table matches the reference to rel 3e-4.
- RTN W4 weight relative error is 0.10-0.12.

## Kernel parity (same quantized weights, fp32 CPU reference)
- Per-layer hidden-state relative error is 3e-5 to 2.4e-4 (`tests/parity_layers.py`).

## Parity vs the bf16 golden dumps (`tests/replay_golden.sh natalia_s64`)
Golden free run: 44 forwards per block.

| engine | teacher-forced argmax agreement | free replay forwards/block |
|---|---|---|
| W4 RTN | 97.8% (s64), 96.5% (s32) | 18-20 |
| W4 GPTQ (default) | 98.6% (s64), 97.6% (s32) | 39 |
| W8 trunk (control, needs `--ctx 256`) | 99.75% (s64) | 44, block ids 128/128 identical to golden |
| W8 trunk + `--kv-fp8` | 99.54% | 44 |

- W8 control per-layer cosine is ≥ 0.9997 at block 0 step 0 and ≥ 0.99996 on the clean pass.
- W8 control at steps 32: 12 forwards/block vs the golden's 14, with 98.7% trajectory agreement.
- fp16 accumulation does not change parity (97.83% either way, RTN).
- Conclusion: the runtime is correct, and the remaining gap to bf16 is W4 weight quantization.
- The study puts teacher-forced agreement at 99.56% for the bf16 floor and 95.4-95.8% for W4 RTN/AWQ/GPTQ.

## Speed (step 5)
Per-op time per forward, from `FLUNG_PROFILE=1` (ungraphed, GPTQ, fp16 accumulate):

| op | ms |
|---|---|
| mlp0 GEMM | 21.1 |
| qkv GEMM | 10.9 |
| mlp2 GEMM | 10.0 |
| head GEMM | 4.8 |
| proj GEMM | 4.1 |
| sampler | 3.1 |
| attention | 1.1 |
| elementwise | ~3.5 |
| total | ~59 |

The same profile is ~72 ms with `--acc32`.

GEMM microbenchmark: W4 runs at 18-22 TFLOPS with fp32 accumulation and 31-38 TFLOPS with fp16 accumulation; W8 runs at 22.7 TFLOPS.

Prompt benchmark (`tests/bench_prompts.sh`, CUDA graphs, seed 1973):

| prompt | steps | tokens | blocks | fwd/block | tok/s | ms/forward | peak VRAM MB |
|---|---|---|---|---|---|---|---|
| gsm8k0 | 64 | 106 | 1 | 14 | 126.6 | 55.8 | 6976 |
| humaneval0 | 64 | 164 | 2 | 13.5 | 86.3 | 65.6 | 6976 |
| chat0 | 64 | 65 | 1 | 18 | 53.9 | 63.5 | 6976 |
| natalia | 64 | 65 | 1 | 50 | 19.2 | 66.4 | 6976 |
| gsm8k0 | 32 | 106 | 1 | 16 | 107.1 | 58.2 | 6930 |
| humaneval0 | 32 | 164 | 2 | 11.5 | 100.8 | 65.1 | 6930 |
| chat0 | 32 | 65 | 1 | 20 | 51.1 | 60.6 | 6930 |
| natalia | 32 | 69 | 1 | 19 | 55.6 | 62.0 | 6930 |

- Weights take 4565 MB in VRAM.
- A 52-token prompt prefills in ~76 ms.
- tok/s is dominated by forwards per block, which varies a lot with near-tie flicker in the stop rule (see SAMPLER_NOTES.md).

## W4A8 option (`--a8`)
Trunk qkv, proj and mlp0 run per-token int8 activations on int8 tensor cores (`mma.m16n8k32.s8.u8`); mlp2
stays fp16-dequant (`FLUNG_A8_MASK`, default 7). The head stays W8.

- GEMM unit check (`tests/a8_gemm_check.sh`): rel 8.6e-3..9.1e-3 vs fp64. Fastest split, int8 conversion included:

  | shape | default | `--a8` |
  |---|---|---|
  | qkv 10752x3584 | 0.315 ms | 0.173 ms |
  | mlp0 19200x3584 | 0.493 ms | 0.331 ms |
  | proj 3584x3584 | 0.142 ms | 0.071 ms |
  | mlp2 3584x9600 | 0.371 ms | 0.170 ms |

- Why mlp2 is excluded: last-prefill-chunk cosine vs golden at layer 5 is 0.9997 with no int8 activations,
  0.9933 with int8 on mlp2 alone, and 0.9848 with all four. The SwiGLU output has outlier channels.
- Teacher-forced argmax agreement, natalia: s64 98.47% (default 98.6%), s32 96.82% (default 97.6%).
  All four ops: 98.40% / 97.15%. qkv+proj only: 98.54% at s64.
- Profile per forward (ungraphed): 43.4 ms, against ~59 ms for the default path.
  mlp0 11.8, mlp2 9.4, qkv 6.6, head 4.3, sampler 3.7, proj 3.0.

Prompt benchmark, same prompts and seed, run back to back on an otherwise idle GPU:

| prompt | steps | default fwd/block | default tok/s | default ms/fwd | `--a8` fwd/block | `--a8` tok/s | `--a8` ms/fwd |
|---|---|---|---|---|---|---|---|
| gsm8k0 | 64 | 14 | 128.0 | 55.2 | 17 | 134.2 | 45.1 |
| humaneval0 | 64 | 13.5 | 86.5 | 65.4 | 24.5 | 69.7 | 46.1 |
| chat0 | 64 | 18 | 57.4 | 59.6 | 41 | 30.0 | 46.1 |
| natalia | 64 | 50 | 20.2 | 63.1 | 19 | 74.7 | 44.2 |
| gsm8k0 | 32 | 16 | 115.2 | 54.1 | 25 | 96.8 | 43.7 |
| humaneval0 | 32 | 11.5 | 109.9 | 59.7 | 12 | 140.9 | 43.1 |
| chat0 | 32 | 20 | 48.4 | 64.0 | 29 | 44.7 | 43.3 |
| natalia | 32 | 19 | 54.1 | 63.8 | 26 | 55.1 | 43.7 |

ms/forward drops 25-30%. tok/s per prompt is dominated by when the stable-argmax stop fires, which moves with
any numeric change (one seed here). Judge tok/s over many prompts and seeds, not this table.

## Context and VRAM
"VRAM used" is device-wide (`cudaMemGetInfo`), measured with no other GPU process running.

| KV | ctx 4096 | ctx 8192 | ctx 12288 |
|---|---|---|---|
| fp16 | 6966 MB | does not fit (8 GB) | - |
| fp8 (`--kv-fp8`) | 5905 MB | 6903 MB | 7901 MB |

- KV costs ~0.49 MB per token with fp16 and ~0.24 MB per token with fp8.
- Largest context under the 7.3 GB budget, interpolated rather than measured: ~4.7k with fp16 KV and ~9.8k with fp8 KV.
- `tests/long_context.sh 150`: a code word placed in 3791 prompt tokens is recalled correctly with the default
  path, with `--a8` and with `--kv-fp8`.
  - Default (fp16 KV, `--ctx 4608`): prefill 1800 ms, peak 7228 MB.
  - `--a8`: prefill 1125 ms, peak 7230 MB.
  - `--kv-fp8`: prefill 1851 ms, peak 6041 MB.

## Mixed-precision engine (`out/flung8b_mix05.eng`)

### Recipe
- Generator: the `ref/make_recipe.py` (sha256 70c54ca8...05d4d8), run on CPU with `--quant out/recipes --budgets 0.5,1.0`.
- Inputs, symlinked into `out/recipes/` so that `golden/quant/` is not written:
  - `golden/quant/layers.jsonl` (sha256 92cded62...b6ce)
  - `golden/quant/matrix_error_proxy.json` (sha256 79d5c4d4...a692)
- `layers.jsonl` holds block results only for blocks 0-8, and only blocks 3, 4, 6 and 8 have positive gain.
- So the 0.5 GB and 1 GB budgets give the same recipe: all four trunk linears of blocks 3, 4, 6 and 8 in W8 (16 matrices, +295 MB).
- `out/flung8b_mix10.eng` is a symlink to mix05.

### Build
`tools/convert.py ... --gptq golden/quant/gptq --recipe out/recipes/mixed_recipe_0.5gb.json`, CPU only.
- File size 4.92 GB.
- W8 blocks: relerr 0.006, against ~0.15 for the W4 blocks.
- Converter peak RSS 6.96 GB, with plain reads, sampled every 5 s.

### VRAM after load
Device-wide, with no other GPU process running.

| KV | ctx | VRAM |
|---|---|---|
| fp16 | 4096 | 7276 MB |
| fp16 | 4352 | 7402 MB |
| fp8 | 8192 | 7213 MB |
| fp8 | 8704 | 7339 MB |

- Peak during generation is ~11 MB above load: 7287 MB at ctx 4096 fp16.
- Largest context under 7.3 GB: 4096 with fp16 KV (13 MB to spare) and ~8.4k with fp8 KV.

### Parity
Teacher-forced argmax agreement on natalia:

| engine | s64 | s32 |
|---|---|---|
| GPTQ | 98.6% | 97.6% |
| mix05 | 98.62% | 97.54% |
| mix05 + `--kv-fp8` | 98.65% | 97.54% |

- mix05 free replay at s64 takes 39 forwards per block, the same as GPTQ (golden: 44).
- The mix shows no measurable parity gain on this prompt.
- Unscaled fp8 KV costs nothing measurable here.

### Speed
Graphed ms/forward, seed 1973, prompts gsm8k0 / humaneval0 / chat0 / natalia:
- s64: 62.2 / 64.5 / 63.9 / 68.6.
- s32: 54.2 / 56.5 / 56.0 / 58.3.
- This is roughly the GPTQ default (54-65 ms); the W8 GEMMs are slower per byte than W4.

## Known gaps
- W4 quality: free-run trajectories diverge from bf16 earlier than the W8 control does.
- FP8 KV is unscaled e4m3.
- `--a8` is opt-in: it costs ~0.1-0.8 pt of teacher-forced agreement on one golden prompt. It has not been run through the task eval.
- Converter peak RSS was 11 GB with mmap reads; it was not re-measured after the switch to plain reads.
