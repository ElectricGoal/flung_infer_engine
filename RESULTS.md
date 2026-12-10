# Measured results

All numbers were measured on the owner's laptop: NVIDIA RTX 4060, 8 GB VRAM (sm_89), 16 GB RAM, nvcc 13.5, driver 620.85.02.
Settings: seed 1973, temperature 0.3, top-p 0.9, stable-stop 4.
Defaults unless stated: engine `out/flung8b.eng` (W4 g128 GPTQ trunk, W8 head and input projection), fp16 KV, `--ctx 4096`, and fp16-accumulate GEMMs.
The engine default is now W4A8 (int8 activations, see "Task eval" below). Sections measured before that
change used fp16 activations: there "default" means what is now `--no-a8`, and `--a8` means today's default.
The GPU was shared with the reference jobs, and runs were serialized with `flock /tmp/flung-gpu.lock`.

## Converter (step 1)
- The engine file is 4.61 GB. The lossless parts check exact: schedule, modulation tables (to fp16), and embed (`tools/check_convert.py`).
- Block 0 through the precomputed table matches the reference to rel 3e-4.
- Peak RAM (RSS, `ru_maxrss`) of the default GPTQ conversion: 7445 MB, CPU only. It took 52 s with the model files already in the page cache. The rebuilt file matched the published one byte for byte (sha256 `3c33ad8b...492f`).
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

## Task eval: W4A8 vs fp16 activations
The eval, binary d875be46, 64 steps, 3 seeds; HumanEval 164 and GSM8K 200 problems per seed, GPTQ engine.

| activations | HumanEval | tok/s | GSM8K | tok/s | peak VRAM |
|---|---|---|---|---|---|
| int8 (`--a8`, now default) | 69.5 | 148 | 88.7 | 104 | 6978 MB |
| fp16 (`--no-a8`) | 68.1 | 104 | 89.5 | 73 | - |

Quality is within noise either way (+1.4 HumanEval, -0.8 GSM8K); throughput is ~1.4x. So W4A8 is the default.

### HumanEval: engine vs the original bf16 model
HumanEval-164, seeds 1973/1974/1975, 64 steps, stable-stop 4, same prompts. The bf16 model ran through
`ref/stream_model.py` on a rented RTX 5060 Ti (16 GB). Both sets of replies were scored again with the current scorer.

| | seed 1973 | seed 1974 | seed 1975 | mean |
|---|---|---|---|---|
| original bf16 | 65.24 | 66.46 | 68.29 | 66.67 |
| engine (W4A8) | 68.90 | 69.51 | 70.73 | 69.72 |

- The engine shows 69.72 here and 69.51 above because the current scorer handles a stray code fence (one more pass).
- Over 492 samples: both right 313, only the engine right 30, only bf16 right 15, both wrong 134.
- Engine minus bf16: +3.05 pt, 95% CI [-0.61, 6.91], sign test p = 0.44 (16 problems better, 11 worse). So there is
  no measurable loss from W4A8, and no proof that the engine is better.
- Garbled code among the failures, judged by reading them: 12 of 164 for bf16 (for example `if5 % 2`), 6 of 149 for
  the engine (for example `range(1 1)`) plus 3 unclear ones. The original model garbles code too, and there is no
  sign that W4A8 adds more. These are small counts and a judgement call.
- 3 correct bf16 answers (HumanEval/41, all seeds) failed only because the closing code fence was missing. Counting
  them would give bf16 about 67.3.
- bf16 is 4 pt under the lab's 70.7 in this setup, so quantization does not explain the gap to the lab number.
- Replies: `eval/results/ref_bf16_humaneval_s64.jsonl` and `eval/results/engine_gptq_a8_humaneval_s64.jsonl`.

## W4A8 (default since the task eval; was `--a8`)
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

### Recall quality past 4k tokens
Default W4A8 engine with `--kv-fp8`, 64 steps, seed 1973. A passphrase ("MAGNOLIA-nn") is hidden at 10%, 50% or 90%
of unrelated filler (GSM8K test questions), then asked for. "Multi" hides four similar passphrases and asks for one.

| Prompt | Start (10%) | Middle (50%) | End (90%) | Multi | Peak VRAM |
|---|---|---|---|---|---|
| ~2k | exact | exact | exact | exact | 5523 MB |
| ~4k | misspelled | exact | exact | exact | 6031 MB |
| ~6k | missed | misspelled | exact | misspelled | 6538 MB |
| ~8k | missed | missed | exact | missed | 7012 MB |
| ~9.5k | missed | missed | exact | missed | 7394 MB |
| ~11k | missed | missed | exact | wrong one | 7771 MB |

- "Misspelled" means the right number with a garbled word (for example "AGNOLIA-15"). "Missed" means the model
  replied that the passphrase is not in the text.
- GSM8K, first 20 problems: 16/20 with no filler, 13/20 with ~8k tokens of filler before the question
  (3 lost, none gained; a small sample).
- bf16 reference (`ref/stream_model.py`) on six of these prompts: it misses the same 8k start, middle and multi
  prompts, finds the 8k end one, and gives the same near-misses at 4k start and 6k middle ("MAGOLIA-15",
  "MAGOLIA-62"). The loss comes from the model, not from W4 weights or the fp8 KV cache.
- In practice: dependable to ~4k tokens, usable with slips to ~6k, and past that only the most recent few
  thousand tokens are really used. The model card does not state the training context length.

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

## Binary used for the eval rows
- Since 20:02 on 2026-12-08, the laptop's `build/flung_engine` is built from commit 0a205fd.
  Its sha256 is d875be46e18491342f762ef9698de14841ac12d2110eb618391141d0ff86a08d.
- 0a205fd adds per-row fp8 KV exponents.
- The previous build was from d2dc914; source-wise it is the same as 8c36906.
- The fp16 KV path is bit-identical across that change: `out/flung8b_gptq.eng`, gsm8k0, s64, seed 1973.
  - Output ids are identical (128/128, 14 forwards per block) in 5 runs: 2 with the 8c36906 build, 3 with 0a205fd.
  - In the A/B repeat, 0a205fd takes 52.4-55.5 ms/forward and 8c36906 takes 54.3-55.5.

## Per-row fp8 KV scales (commit 0a205fd)
- Each (layer, head, token) row of K and of V is stored as e4m3 codes plus an int8 exponent e.
- e is chosen so the row's absmax times 2^-e lands in (224, 448]; it is clamped to [-24, 7].
- Attention multiplies by 2^e while widening the codes to fp16.
- Cost: 1 byte per 64 B row, +1.6% of fp8 KV.
- No calibration is needed, and a later prompt can never exceed the scale.
- `FLUNG_KV_UNSCALED=1` writes e = 0 (the old unscaled e4m3) for A/B.

## qkv+proj W8 engine (`out/flung8b_qp.eng`, `recipes/qp.json`)
- Built from GPTQ W4 with qkv and proj in W8 in every block (68 matrices); 5.49 GB, weights 5439 MB in VRAM.
- Converter relerr: 0.006 on the W8 matrices.

### VRAM after load, fp8 KV
| ctx | VRAM after load |
|---|---|
| 4096 | 6796 MB (peak 6807 MB) |
| 6144 | 7304 MB |
| 8192 | 7811 MB |

- Max ctx under 7.3 GB is ~6.0k with fp8 KV, and ~2.9k with fp16 KV (interpolated from the KV size, not measured).
- So 4k context needs `--kv-fp8`.

### Parity
Natalia teacher-forced argmax agreement:

| KV cache | s64 | s32 |
|---|---|---|
| fp8, scaled | 98.79% | 97.21% |
| fp8, unscaled | 98.77% | 97.54% |
| GPTQ engine with fp16 KV, for reference | 98.6% | 97.6% |

- Both the gain over GPTQ and the scaled vs unscaled difference are within noise on this one prompt.
- Free replay at s64: 20 forwards per block (golden: 44).

### Speed and long context
- Graphed ms/forward with fp8 KV:
  - s64: 59.4 / 66.5 / 60.9 / 59.5 for gsm8k0 / humaneval0 / chat0 / natalia.
  - s32: 61.1 / 66.7 / 59.2 / 57.4 for the same prompts.
- The code word in a 3791-token prompt is recalled at ctx 4096 with fp8 KV, with a peak of 6807 MB.

## proj W8 + late down W8 engine (`out/flung8b_pd.eng`, `recipes/pd.json`)
- proj is W8 in every block, and mlp.2 is W8 in blocks 18-33 (50 matrices).
- The file is 5.11 GB, and the weights take 5059 MB in VRAM.

### VRAM after load
| KV | ctx | VRAM |
|---|---|---|
| fp16 | 3584 | 7213 MB |
| fp16 | 3840 | 7335 MB |
| fp16 | 4096 | 7461 MB (peak 7471 MB) |
| fp16 | 4352 | 7587 MB |
| fp8 | 4096 | 6416 MB |
| fp8 | 6144 | 6924 MB |
| fp8 | 8192 | 7431 MB |

- Max ctx under 7.3 GB is ~3.7k with fp16 KV and ~7.6k with fp8 KV.
- ctx 4096 with fp16 KV peaks at 7471 MB, which is the ~7.45 GB target.

### Parity
Natalia teacher-forced argmax agreement:

| KV cache | s64 | s32 |
|---|---|---|
| fp16 | 98.95% | 97.77% |
| fp8, scaled | 98.97% | 97.88% |
| fp8, unscaled | 98.92% | 97.88% |

- This is the highest of the W4-based engines on this prompt. GPTQ gives 98.6% / 97.6%, and qp gives 98.79% / 97.21% with fp8 KV.
- The margin is still a few tokens out of 1.8k-5.6k.
- Free replay at s64: 33 forwards per block with fp16 KV and 40 with fp8 KV (golden: 44).

### Speed and long context
- Graphed ms/forward with fp16 KV:
  - s64: 58.5 / 63.6 / 64.1 / 67.9 for gsm8k0 / humaneval0 / chat0 / natalia.
  - s32: 62.9 / 66.1 / 64.5 / 58.9 for the same prompts.
- The code word in a 3791-token prompt is recalled at ctx 4096 with fp16 KV, with a peak of 7471 MB.

## Known gaps
- W4 quality: free-run trajectories diverge from bf16 earlier than the W8 control does.
- FP8 KV scales (per-row, 0a205fd) show no measurable parity effect vs unscaled on natalia in any engine tested.
- W4A8 (default) costs ~0.1-0.8 pt of teacher-forced agreement on one golden prompt; the task eval shows no quality loss.
- Converter peak RSS: 7445 MB with plain reads (default GPTQ conversion, re-measured). The earlier mmap version peaked at 11 GB.
