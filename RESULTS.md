# Measured results

Unless a section says NVIDIA L4, numbers were measured on the owner's laptop: NVIDIA RTX 4060, 8 GB VRAM (sm_89), 16 GB RAM, nvcc 13.5, driver 620.85.02.
Settings: temperature 0.3, top-p 0.9, stable-stop 4; seed 1973 where no seeds are given.
Defaults unless stated: fp16 KV, `--ctx 4096`, and fp16-accumulate GEMMs. The default weights are Orbit since 2026-12-18. Before that they
were SVDQ (from 2026-12-17) and GPTQ v1; sections that measured another set say so.
Speeds and task scores are for the current engine (2026-12-17). Those of earlier builds were removed; they are in the git history (46b5a20).
The GPU was shared with the reference jobs, and runs were serialized with `flock /tmp/flung-gpu.lock`.

## Converter (step 1)
- The engine file is 4.46 GB with Orbit, 5.28 GB with SVDQ and 4.61 GB with GPTQ. The lossless parts check exact: schedule, modulation tables (to fp16), and embed (`tools/check_convert.py`).
- Block 0 through the precomputed table matches the reference to rel 3e-4.
- Peak RAM (RSS, `ru_maxrss`) of the GPTQ v1 conversion: 7445 MB, CPU only. It took 52 s with the model files already in the page cache. The rebuilt file matched the published one byte for byte (sha256 `3c33ad8b...492f`).
- SVDQ conversion from the published `svdq/` weights: peak 7174 MB, 35 s. Against the published `flung8b_svdq.eng`, 894 tensors, all quantized weights
  included, are identical. The embedding and the modulation tables differ in the last fp16 digit of about 0.1% of their values, because the published
  file was converted on another machine. That is enough for a reply to take another path.
- Orbit conversion (`--orbit 4 --orbit-twice mlp.2`) needs only the original model. CPU only: peak 7144 MB, 160 s while the GPU ran other jobs.
  With a CUDA torch it takes 55 s. The published `flung8b_orbit.eng` was converted with a CUDA torch. A rebuild with CUDA has the same quantized
  weights and differs in the last fp16 digit of about 0.05% of the modulation table entries. A CPU-only rebuild also differs in 771 of the
  2.6 billion bytes of 4-bit codes and in the last digit of some row scales; `tools/check_convert.py` passes on it and its agreement with bf16
  is 93.10% (published file: 93.00%).
- RTN W4 weight relative error is 0.10-0.12.

## Kernel parity (same quantized weights, fp32 CPU reference)
- Per-layer hidden-state relative error is 3e-5 to 2.4e-4 (`tests/parity_layers.py`).

## Parity vs the bf16 golden dumps (`tests/replay_golden.sh natalia_s64`)
Golden free run: 44 forwards per block.

| engine | teacher-forced argmax agreement | free replay forwards/block |
|---|---|---|
| W4 RTN | 97.8% (s64), 96.5% (s32) | 18-20 |
| W4 GPTQ, fp16 activations (`--no-a8`) | 98.6% (s64), 97.6% (s32) | 39 |
| W4A8 GPTQ v1, per-group | 98.54% (s64), 97.49% (s32) | 31 (s64) |
| W4A4 SVDQ | 97.46% (s64), 95.20% (s32) | not run |
| W4A4 Orbit (default) | 97.23% (s64), 95.31% (s32) | not run |
| W8 trunk (control, needs `--ctx 256`) | 99.75% (s64) | 44, block ids 128/128 identical to golden |
| W8 trunk + `--kv-fp8` | 99.54% | 44 |

- The first four rows and the W8 rows were measured before the output head moved to int8. That changes argmax agreement by -0.02 points [-0.06, 0.03] (187 steps, 4 prompts).
- W8 control per-layer cosine is ≥ 0.9997 at block 0 step 0 and ≥ 0.99996 on the clean pass.
- W8 control at steps 32: 12 forwards/block vs the golden's 14, with 98.7% trajectory agreement.
- fp16 accumulation does not change parity (97.83% either way, RTN).
- Conclusion: the runtime is correct, and the remaining gap to bf16 is W4 weight quantization.
- The study puts teacher-forced agreement at 99.56% for the bf16 floor and 95.4-95.8% for W4 RTN/AWQ/GPTQ.

## Speed
Graphed ms/forward, stop rule off, fp8 KV. RTX 4060: median of 21 alternating runs of all four on a warm GPU (2026-12-18). L4: median of 7.
Orbit was not run on the L4.

| | RTX 4060, gsm8k0 | L4, gsm8k0 | L4, humaneval0 |
|---|---|---|---|
| GPTQ v1 | 33.2 | 25.0 | 25.3 |
| GPTQ v2 | 33.3 | 25.5 | 25.6 |
| SVDQ | 28.3 | 24.5 | 24.7 |
| Orbit (default) | 22.0 | not run | not run |

Whole exams, reply tokens per second (prefill included). RTX 4060: seeds 1973-1975. L4: seeds 1976-1980.

| | GPU | HumanEval | GSM8K | MBPP | SVAMP | ms/forward | peak VRAM |
|---|---|---|---|---|---|---|---|
| GPTQ v1 | RTX 4060 | 181 | 134 | 111 | 114 | 34.3-35.5 | 6981 MB |
| SVDQ | RTX 4060 | 189 | 145 | 99 | 125 | 30.1-30.9 | 7650 MB |
| Orbit (default) | RTX 4060 | 232 | 167 | 156 | 142 | 23.4-24.1 | 6821 MB |
| GPTQ v1 | L4 | 231 | 170 | 147 | 144 | 26.9-27.7 | 7040 MB |
| GPTQ v2 | L4 | 233 | 176 | 146 | 143 | 26.7-27.6 | 7040 MB |
| SVDQ | L4 | 216 | 169 | 117 | 142 | 26.3-27.3 | 7709 MB |

- tok/s also depends on how long the replies are and how many forwards they take: SVDQ writes shorter MBPP replies. On the L4 an average answer
  takes 0.77-0.79 s with all three.
- Under the steady load of the exams the L4 reaches its 72 W limit and the laptop about 80 C; both then lower their clock. Single laptop runs vary by
  5-10%, so compare alternating runs only. The first runs on a cool laptop are faster: 28.9 ms for v1, 27.2 for SVDQ.
- Blocks need 17-19 forwards on HumanEval and 22-25 on GSM8K, of at most 64. Orbit needs the most (19 and 25, against 18 and 22 for SVDQ
  and 17 and 22 for GPTQ v1): its words settle a little later. Its tok/s is still the highest, because each forward is shorter.

Per-op ms per forward on the L4, from `FLUNG_PROFILE=1` (ungraphed):

| op | GPTQ v1 | SVDQ |
|---|---|---|
| mlp0 GEMM | 8.1 | 8.6 |
| mlp2 GEMM | 4.6 | 4.8 |
| qkv GEMM | 4.4 | 4.9 |
| proj GEMM | 2.1 | 2.5 |
| head GEMM | 2.6 | 2.6 |
| norms, SwiGLU, residual, RoPE | 3.2 | 1.5 |
| attention | 0.7 | 0.7 |
| input projection | 0.2 | 0.2 |
| sampler | 0.1 | 0.1 |
| total | 26.0 | 25.9 |

SVDQ's GEMM rows include the low-rank branch, quantizing, and most of the norm and SwiGLU work. Orbit was not profiled per op.

## Compared with GGUF files in llama.cpp
[Luro-FLUNG-8B-Heretic-GGUF](https://huggingface.co/therealluro/Luro-FLUNG-8B-Heretic-GGUF) is FLUNG 8B as GGUF files, with a patch that adds the model and its sampler to llama.cpp.
I ran its three files that fit fully in 8 GB against the default engine file (Orbit) on the same RTX 4060 laptop, 2026-12-18.

- Same on both sides: HumanEval (164 problems) and GSM8K (first 200), my prompts and grading, seeds 1973-1975, 64 steps, stop rule 4,
  temperature 0.3, top-p 0.9, at most 1024 new tokens, context 4096.
- llama.cpp at commit `0a06981` with the patch from that repo, built with CUDA, served by `llama-flung-server`, all 35 layers on the GPU (`-ngl 99`).
- The runs alternate: one seed with the engine, then the same seed with each GGUF file.

| | Orbit, this engine | IQ4_XS | Q4_K_M | Q3_K_M |
|---|---|---|---|---|
| file | 4.46 GB | 5.10 GB | 5.86 GB | 4.79 GB |
| peak VRAM | 6821 MB | 6722 MB | 7436 MB | 6484 MB |
| HumanEval, 3 seeds | **68.09** (67.1 68.9 68.3) | 66.26 (65.2 66.5 67.1) | 65.85 (66.5 68.3 62.8) | 61.18 (62.8 58.5 62.2) |
| GSM8K, 3 seeds | 88.00 (87.5 88.5 88.0) | **90.00** (90.0 90.0 90.0) | 89.00 (89.5 87.5 90.0) | 89.33 (90.5 89.0 88.5) |
| HumanEval minus Orbit, per problem | | -1.83 [-6.50, +2.64] p=1.00 | -2.24 [-6.71, +2.03] p=0.35 | -6.91 [-12.20, -1.63] p=0.02 |
| GSM8K minus Orbit, per problem | | +2.00 [-0.33, +4.50] p=0.36 | +1.00 [-1.50, +3.67] p=1.00 | +1.33 [-1.00, +3.67] p=0.33 |
| s per reply, HumanEval / GSM8K | **0.96 / 0.93** | 2.99 / 2.84 | 2.97 / 3.11 | 3.09 / 3.42 |
| tok/s, all tokens / all time, HumanEval / GSM8K | **187.9 / 141.7** | 62.5 / 46.2 | 62.3 / 41.6 | 60.2 / 38.3 |
| tok/s, mean over replies, HumanEval / GSM8K | **222.9 / 162.6** | 74.4 / 56.2 | 75.8 / 50.3 | 74.5 / 46.1 |
| reply tokens, HumanEval / GSM8K | 180 / 132 | 187 / 131 | 185 / 130 | 186 / 131 |
| blocks per reply, HumanEval / GSM8K | 1.91 / 1.49 | 1.98 / 1.48 | 1.95 / 1.46 | 1.97 / 1.49 |

Where the time goes, first 30 GSM8K questions, seed 1973 (`llama-flung-cli -v` prints the forwards; the server does not):

| | forwards per block | ms per denoise forward | tok/s |
|---|---|---|---|
| Orbit, this engine | 25.4 | 23.6 | 137.9 |
| IQ4_XS | 25.6 | 69.1 | 46.5 |
| Q4_K_M | 26.5 | 74.8 | 41.4 |
| Q3_K_M | 26.8 | 74.7 | 39.5 |

- Time from prompt to last token is 3.0 to 3.7 times shorter with the engine. Both sides write replies of the same length and take the same
  number of forwards per block, so the whole difference is the time of one forward: 23.6 ms against 69 to 75 ms.
- Accuracy is level with IQ4_XS and Q4_K_M on both exams. The only difference that is not explained by luck is Q3_K_M on HumanEval (-6.9 points).
  The GGUF files score 1 to 2 points higher on GSM8K; every interval includes 0.
- Time: prefill + decode for the engine, wall time of the HTTP request for llama.cpp (the server's own timer agrees within 2 ms). The other
  speed tables in this file use the mean over replies, which is why 222.9 / 162.6 are close to their 232 / 167.
- With its automatic choice the llama.cpp runner keeps 1 of 35 layers on the CPU for IQ4_XS and 4 for Q4_K_M on this card; on 3 questions
  Q4_K_M then ran at 19 tok/s against 42 with all layers on the GPU. The table has all layers on the GPU.
- I did not profile llama.cpp. On this side a forward is int4 x int4 on integer tensor cores with the weights read in register order, one
  CUDA graph per forward ([next section](#how-the-engine-is-made-fast)); the GGUF files keep the activations in floating point.

Limits of the comparison:
- The weights are not the same. That model is an abliterated edit of FLUNG 8B (a rank-50 edit after each block's attention and MLP), so the
  accuracy rows mix the edit, the quantization and the runner. The original model was not run in llama.cpp.
- The noise generators differ, so replies agree in length and score, not token for token.
- Not run: the NVFP4 file (made for RTX 50 cards), Q5_K_M and larger (they do not fit in 8 GB), MBPP, SVAMP, long prompts, other GPUs.
- Forwards per block of the GGUF files come from 30 questions, not from the whole exams.

Rows: `eval/results/engine_cmp_orbit_*` and `engine_luro_*`. Scripts and logs: `eval/gguf/`. How to repeat: [eval/README.md](eval/README.md#gguf-files-in-llamacpp).

## How the engine is made fast
A block is only 128 tokens, so each weight is used few times per read and DRAM reads are a large part of a forward. Most of this is about touching
memory less.

| what | for | why it helps |
|---|---|---|
| Int8 activations on int8 tensor cores, one scale per token and group of 128 (`gemm_a8.cu`) | GPTQ | the trunk GEMMs take about half the time of fp16 activations: mlp0 20.3 -> 10.3 ms, qkv 10.5 -> 5.6, mlp2 9.6 -> 5.0, proj 4.0 -> 2.6 (RTX 4060, per forward) |
| Int8 output head that also writes the best score of every 128 vocabulary entries (`head.cu`) | all | 2.6 ms, and the sampler needs no scan of its own |
| Sampler opens only the vocabulary chunks that can hold a kept token (`sampler.cu`) | all | 0.1 ms, same output as a full scan on the same logits |
| Weights, scales and int4 activations stored in tensor-core register order (`gemm_a4.cu`) | SVDQ, Orbit | read straight into registers: no shared memory, no barriers |
| `V x` summed while x is quantized, `U (V x)` added at the end of the GEMM | SVDQ | the low-rank branch needs no extra pass over the activations |
| Zero points packed to 4 bits at load (lossless) and applied as extra ranks | SVDQ | 2.5 bytes read per weight group |
| LN + modulation computed inside the quantize kernel | SVDQ | two kernels per layer less |
| SwiGLU at the end of the mlp0 GEMM, gate and value columns paired at load | SVDQ, Orbit | 2.5 MB written per layer, which fits in the L2 |
| One scale per weight row and per token; no group scales, zero points or low-rank branch (`gemm_orbit.cu`) | Orbit | the GEMM reads only 4-bit codes and does one multiply per output: 22.0 ms per forward against 28.3 for SVDQ |
| Rotating, LN + modulation and quantizing in one kernel that writes int4 codes in register order | Orbit | one pass over the activations per linear; the rotation (gather, signs, Hadamard) runs in registers |
| CUDA graphs | all | one launch per forward |
| Stop when the block's argmax is unchanged for 4 steps | all | 17-22 forwards per block, not 64 |

Register-order storage and merging the low-rank branch into the other kernels are ideas from [Nunchaku](https://github.com/nunchaku-ai/nunchaku);
the code is written for this model.

Tried, no gain: prefetching weights one step ahead, other tile shapes and register counts, more K splits, `prefetch` instructions (they do
not bring data into the L2 on this GPU), and a second kernel that loads weights ahead of the GEMM (it hung).

Engine files with a low-rank branch on int8-activation linears are not supported; none was published.

## Weight versions
Four sets of 4-bit trunk weights for the same model. All four are on [Hugging Face](https://huggingface.co/ElectricGoal/flung-8b-engine);
the [README](README.md#weight-versions) has the download and convert commands. The head and input projection are the same W8.

| | GPTQ v1 | GPTQ v2 | SVDQ | Orbit (default) |
|---|---|---|---|---|
| engine file on Hugging Face | `flung8b_gptq.eng` | `flung8b_gptq_v2.eng` | `flung8b_svdq.eng` | `flung8b_orbit.eng` |
| weights only | `gptq/` | `gptq_v2/` | `svdq/` | not needed: made from the original model in about a minute |
| weights | 4-bit, groups of 128 | 4-bit, groups of 128 | 4-bit, groups of 64, plus a rank-128 fp16 branch | 4-bit on one fixed grid, one scale per row, in a rotated basis |
| activations | int8, groups of 128 | int8, groups of 128 | int4, groups of 64 | int4 on the same grid, one scale per token, rotated |
| calibration prompts | 6, written by hand: 2 chat, 2 code, 2 math | 256: 128 general, 64 math, 64 code | same 256 as v2 | none |
| GSM8K questions among them | 2, from the training set | none | none | none |
| rounding fitted to | the layer inputs in bf16 | the inputs after int8 rounding | the inputs after int4 rounding | nothing: nearest level after the rotation |
| damping | 0.01 | 0.001 | 0.001 | - |
| layer error on 16 held-out prompts, v1 = 1 | 1 | 0.72 | 1.00 | not measured |

**What differs between the two GPTQ versions:** only the calibration. The file format, size, speed and memory are the same.
v2 uses more prompts, none from GSM8K, MBPP, HumanEval or SVAMP, and fits the rounding to the int8 inputs the engine really
uses. That makes v2 the cleaner comparison, but its scores are not measurably better (below).

**What Orbit is:** [OrbitQuant](https://arxiv.org/abs/2607.02461) adapted to integer tensor cores. Every trunk linear computes `(W Pi^T)(Pi x)`,
where `Pi` is a fixed random rotation (permutation, signs, Hadamard transform per block of 512 or 128). After it, weight rows and inputs look
Gaussian, so one fixed 4-bit grid fits all of them and nothing is calibrated. The design, the differences from the paper and how it was chosen
are in [ORBITQUANT.md](ORBITQUANT.md).

**Why Orbit is the default:** the least time per forward on the RTX 4060 (22.0 ms against 28.3 for SVDQ and 33.2 for GPTQ v1), the least
VRAM (6821 MB at the default context, against 7643 and 6976), the smallest file, and the same score as GPTQ v1 over all 764 problems.
It also recalls facts from further back in a long prompt than GPTQ v1 and SVDQ (see [Recall in long prompts](#recall-in-long-prompts)). Its weak points: the lowest
step-by-step agreement with bf16 (93.0%), about 3 more forwards per block than GPTQ v1, and it was not run on the L4.

**SVDQ** was the default before: 0.8 GB more VRAM than Orbit and a HumanEval score 3.8 points under v1 that may or may not be chance (p = 0.07).

The 256 prompts are in `golden/quant/refit/calib_mixed_prompts.jsonl` (240 fitted, 16 held out). They are a fixed random pick from
[Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k),
[MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) (training set) and
[CodeAlpaca 20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k).

### Scores
64 steps, 8 seeds (1973-1980), 6,112 answers per set. HumanEval has 164 problems, the others 200. Seeds 1973-1975 of v1 and SVDQ and all seeds
of Orbit ran on the RTX 4060, everything else on an L4 (24 GB, sm_89, Google Colab, CUDA 13.0). The two GPUs give the same replies: 800 of 800 compared.

| | HumanEval | GSM8K | MBPP | SVAMP | all 764 problems |
|---|---|---|---|---|---|
| GPTQ v1 | 69.21 | 89.19 | 67.69 | 85.38 | 78.27 |
| GPTQ v2 | 66.46 | 88.88 | 66.88 | 85.81 | 77.50 |
| SVDQ | 65.40 | 88.62 | 66.56 | 87.75 | 77.63 |
| Orbit (default) | 68.52 | 88.00 | 67.81 | 87.00 | 78.27 |

Paired per problem, minus v1, in points with 95% CI and sign test p:

| | HumanEval | GSM8K | MBPP | SVAMP | all 764 problems |
|---|---|---|---|---|---|
| GPTQ v2 | -2.74 [-5.95, 0.30] p=0.28 | -0.31 [-2.25, 1.44] p=0.47 | -0.81 [-3.94, 2.31] p=0.20 | +0.44 [-1.38, 2.44] p=0.85 | -0.77 [-2.01, 0.49] p=0.42 |
| SVDQ | -3.81 [-7.77, 0.23] p=0.07 | -0.56 [-2.94, 1.69] p=1.0 | -1.12 [-4.50, 2.38] p=0.50 | +2.38 [-0.06, 5.06] p=0.50 | -0.64 [-2.18, 0.90] p=0.35 |
| Orbit | -0.69 [-4.50, 3.12] p=0.64 | -1.19 [-3.56, 1.06] p=1.0 | +0.12 [-2.88, 3.25] p=0.59 | +1.62 [-0.50, 3.94] p=0.56 | +0.00 [-1.39, 1.47] p=0.81 |

Per seed, 1973 to 1980:

| | HumanEval | GSM8K | MBPP | SVAMP |
|---|---|---|---|---|
| GPTQ v1 | 67.7 67.7 71.3 69.5 71.3 69.5 69.5 67.1 | 87.5 89.5 90.5 89.0 90.5 88.5 88.0 90.0 | 67.0 67.5 68.5 67.0 68.5 68.0 67.0 68.0 | 85.5 84.5 84.5 85.5 87.0 85.5 85.5 85.0 |
| GPTQ v2 | 63.4 66.5 70.1 64.6 68.3 64.6 66.5 67.7 | 88.5 89.5 88.0 90.5 88.5 89.0 90.0 87.0 | 67.5 68.0 63.0 67.0 67.0 68.0 66.0 68.5 | 86.0 85.5 85.0 86.5 87.0 85.0 86.5 85.0 |
| SVDQ | 64.6 68.3 63.4 67.1 66.5 64.6 65.9 62.8 | 88.5 90.0 86.0 88.5 88.5 89.5 89.0 89.0 | 65.0 66.5 66.0 66.5 66.5 66.0 69.0 67.0 | 89.5 87.5 87.0 87.0 88.0 88.0 87.0 88.0 |
| Orbit | 67.1 68.9 68.3 70.7 68.3 69.5 67.7 67.7 | 87.5 88.5 88.0 89.0 89.0 87.5 85.5 89.0 | 66.0 67.5 68.0 67.5 67.0 68.0 68.0 70.5 | 87.0 86.5 86.5 86.5 88.0 88.0 87.0 86.5 |

- No version is measurably better or worse than v1: every range includes 0.
- Orbit minus SVDQ: HumanEval +3.12 [-0.15, 6.55] p=0.16, all 764 problems +0.64 [-0.77, 2.03] p=0.15.
- A lower layer error did not give higher scores, and neither did a higher step-by-step agreement with bf16.
- Against bf16 step by step, on the reference's own inputs (8 golden runs of 4 prompts, 187 steps, `tests/forced_all.sh`): Orbit picks the same
  token 93.0% of the time, SVDQ 93.4%, GPTQ v1 95.3%. On natalia_s64 alone: 97.23%, 97.46% and 98.58%.
- 5 of Orbit's 1,600 GSM8K replies ran into the 1024-token limit (GPTQ v1: 1, SVDQ: 0). They count as wrong unless the answer was already written.
- SVDQ needs about 0.7 GB more than v1, so on an 8 GB card use `--kv-fp8` or a smaller `--ctx` if other programs need VRAM (see [Context and VRAM](#context-and-vram)).

### Other calibration data I tried
Same two methods, other prompts; 3 seeds, run before the last speed changes to the engine. Not recommended, listed so the choice above is visible.

| | calibration prompts | HumanEval | GSM8K | weights |
|---|---|---|---|---|
| GPTQ refit | v1's six + GSM8K and MBPP training questions | 68.70 | 90.17 | [earlier `gptq_v2/`](https://huggingface.co/ElectricGoal/flung-8b-engine/tree/ad683b93400f77567f9a508986527a0aaae316ac/gptq_v2) |
| GPTQ refit | general + code, no math | 64.63 | 89.00 | not published |
| SVDQ | v1's six + GSM8K and MBPP training questions | 65.45 | 88.00 | not published |

The first one looks best on GSM8K, but it was calibrated on GSM8K training questions, so that gain may come from matching the test's
style. That is why it was replaced.

### Files and how to repeat it
- Replies, `eval/results/engine_<tag>_<task>_s64.jsonl`, seeds 1973-1975 then 1976-1980: v1 `fast_gptq`, `l4_head_new`; v2 `l4_fast_gptq_v2`,
  `l4_5s_gptq_v2_new`; SVDQ `fast_svdq`, `l4_5s_svdq_new`; Orbit `orbit` (all 8 seeds). The calibration rows above: `l4_gptq_bench`, `l4_gptq_general`, `l4_svdq_bench`.
- Table: `python eval/compare.py --task mbpp l4_head_new l4_5s_gptq_v2_new l4_5s_svdq_new`.
- Layer errors: `golden/quant/refit/layer_error_<version>.jsonl`.
- Make the Orbit file (no calibration, any machine that can run the converter):
  `python tools/convert.py models/flung-8b out/flung8b.eng --orbit 4 --orbit-twice mlp.2`
- Make the GPTQ v2 and SVDQ weights (a GPU with about 20 GB of VRAM and about 110 GB of disk):

```sh
python ref/svdq_run.py collect  --model models/flung-8b --data out/calib --source mixed --prompts 256 --rows-per-pass 5
python ref/svdq_run.py quantize --model models/flung-8b --data out/calib --abits 8 --rank 0   --out out/gptq_v2   # GPTQ v2
python ref/svdq_run.py quantize --model models/flung-8b --data out/calib --abits 4 --rank 128 --out out/svdq      # SVDQ
```

  Both outputs load with `tools/convert.py --svdq <dir>`. The published `gptq_v2/` holds the same numbers under the key names of
  `gptq/`, so it loads with `--gptq`.

## HumanEval: engine vs the original bf16 model
HumanEval-164, seeds 1973/1974/1975, 64 steps, stable-stop 4, same prompts and scorer. The bf16 model ran with its official,
unmodified code on an NVIDIA L4 (`eval/bf16_humaneval.py`).

| | seed 1973 | seed 1974 | seed 1975 | mean |
|---|---|---|---|---|
| original bf16 | 68.90 | 69.51 | 68.29 | 68.90 |
| engine, Orbit (default) | 67.07 | 68.90 | 68.29 | 68.09 |
| engine, SVDQ | 64.63 | 68.29 | 63.41 | 65.44 |
| engine, GPTQ v1 | 67.68 | 67.68 | 71.34 | 68.90 |

- Orbit minus bf16: -0.81 pt, 95% CI [-4.67, 3.25], sign test p = 0.33 (10 problems better, 16 worse), so no measurable loss.
- SVDQ minus bf16: -3.46 pt [-7.93, 0.81], p = 0.11. The range includes 0, so a loss is not proven, but it is not ruled out either.
- GPTQ v1 minus bf16: 0.0 pt [-3.66, 3.46], p = 1.0 (14 problems better, 14 worse), so no measurable loss. GPTQ v2: -2.24 [-6.10, 1.63], p = 0.28.
- GPTQ v1 over 492 samples: both right 316, only the engine right 23, only bf16 right 23, both wrong 130.
- The original model writes garbled code too (for example `range(1 1)`).
- bf16 is 1.8 pt under the lab's 70.7 in this setup, so quantization does not explain all of the gap to the lab number.
- This run replaces an earlier one that scored 66.67 (65.24 / 66.46 / 68.29). That one streamed the model block by block
  (`ref/stream_model.py`) on a rented RTX 5060 Ti. The two runs differ by 2.24 pt [-0.41, 5.08], p = 0.50, which is
  within noise: expect a 3-seed mean to move by about 2 pt.
- Replies: `eval/results/ref_bf16_l4_humaneval_s64.jsonl` (this run), `eval/results/ref_bf16_humaneval_s64.jsonl` (the
  earlier one), `eval/results/engine_fast_gptq_humaneval_s64.jsonl`, `eval/results/engine_orbit_humaneval_s64.jsonl`.

## W4A8, per-group activations
All four trunk linears of GPTQ run int8 activations on int8 tensor cores (`mma.m16n8k32.s8.u8`), one scale per token and group
of 128 (`FLUNG_A8_MASK`, default 15). One scale per token is not enough: the SwiGLU output has outlier channels that would ruin the rest of the row.

- GEMM unit check (`tests/a8_gemm_check.sh`): rel 6.5e-3 vs fp64 on every shape.
- Error added by int8 activations, against the same build with `--no-a8 --acc32`:

  | pass | prompt | last-layer rel. err / argmax agreement |
  |---|---|---|
  | last prefill chunk | gsm8k0 | 0.015 / 97.7% |
  | last prefill chunk | humaneval0 | 0.023 / 97.7% |
  | block 0, step 0 | gsm8k0 | 0.029 / 96.1% |
  | block 0, step 0 | humaneval0 | 0.047 / 95.3% |

- Teacher-forced argmax agreement with the bf16 goldens (measured with the fp16 output head):

  | golden run | steps | int8 activations | fp16 activations (`--no-a8`) |
  |---|---|---|---|
  | natalia_s64 | 44 | 98.54% | 98.62% |
  | natalia_s32 | 14 | 97.49% | 97.66% |
  | gsm8k0_s64 | 17 | 93.20% | 93.48% |
  | gsm8k0_s32 | 18 | 93.75% | 94.01% |
  | chat0_s64 | 27 | 92.65% | 92.33% |
  | chat0_s32 | 23 | 93.61% | 93.61% |
  | humaneval0_s64 | 23 | 95.11% | 95.14% |
  | humaneval0_s32 | 21 | 95.31% | 95.61% |
  | all steps | 187 | 95.28% | 95.35% |

  Int8 activations cost 0.07 pt over all steps. Most of the remaining gap to bf16 comes from the W4 weights.
- When more than 2048 tokens fall in the histogram bin at the top-p cutoff, the sampler keeps that whole bin. In the 24,448 benchmark replies above
  the overflow fallback was never used.

## Context and VRAM
Peak VRAM in MB on the RTX 4060 for one gsm8k0 reply. It is device-wide (`cudaMemGetInfo`), with almost nothing else on the GPU (38 MB).

| weights | KV | ctx 2048 | ctx 4096 | ctx 4608 | ctx 5120 | ctx 6144 | ctx 8192 | ctx 9216 | ctx 10240 |
|---|---|---|---|---|---|---|---|---|---|
| Orbit (default) | fp16 | 5823 | 6821 | 7073 | 7320 | - | - | - | - |
| Orbit (default) | fp8 (`--kv-fp8`) | - | 5777 | - | - | 6284 | 6792 | 7043 | 7299 |
| SVDQ | fp16 | 6645 | 7643 | 7895 | 8142 | - | - | - | - |
| SVDQ | fp8 (`--kv-fp8`) | - | 6599 | - | - | 7106 | 7614 | 7866 | - |
| GPTQ v1 | fp16 | 5978 | 6976 | 7228 | 7475 | - | - | - | - |
| GPTQ v1 | fp8 (`--kv-fp8`) | - | 5932 | - | - | 6440 | 6947 | 7199 | - |

- KV costs ~0.49 MB per token with fp16 and ~0.24 MB per token with fp8.
- Largest context under the 7.3 GB budget, interpolated rather than measured: Orbit ~5.1k with fp16 KV and ~10.2k with fp8 KV, GPTQ ~4.7k and
  ~9.6k, SVDQ ~3.4k and ~6.9k.
- With Orbit the default `--ctx 4096` takes 6.8 GB, under that budget. With SVDQ it is over it (7.6 GB): that runs on the laptop, whose desktop
  barely uses the NVIDIA GPU, and needs `--kv-fp8` if other programs do.
- `tests/long_context.sh 150`: a code word placed in 3791 prompt tokens is recalled correctly at `--ctx 4608` by Orbit with fp16 KV
  (peak 7073 MB) and with `--kv-fp8` (peak 5907 MB), by SVDQ with `--kv-fp8` (peak 6729 MB), and by GPTQ v1 with fp16 KV, with `--no-a8`
  and with `--kv-fp8` (peak 6062 MB).

### Recall in long prompts
RTX 4060, 64 steps, seed 1973, `--kv-fp8`. `eval/recall.py` hides a passphrase (like "MEADOW-95") in unrelated filler
(GSM8K test questions that the exams don't use) at 10% (start), 50% (middle) or 90% (end) of the prompt, then asks for it.
"Multi" hides four similar passphrases and asks for one. Each cell has 20 prompts, each with its own passphrase and
filler order, and every weight set gets the same prompts. The numbers are exact answers out of 20, as bf16 / GPTQ v1 / SVDQ / Orbit.
bf16 is the official code (`eval/bf16_recall.py`), which is slow on an 8 GB card, so I ran it on four cells only ("-" = not run).

| Prompt | Start (10%) | Middle (50%) | End (90%) | Multi | Peak VRAM, GPTQ v1 / SVDQ / Orbit |
|---|---|---|---|---|---|
| ~2k | - / 19 / 20 / 20 | - / 20 / 20 / 20 | - / 20 / 19 / 20 | - / 18 / 20 / 19 | 5492 / 6158 / 5336 MB |
| ~3k | 16 / 17 / 16 / 17 | - / 20 / 18 / 20 | - / 18 / 19 / 19 | - / 15 / 16 / 19 | 5726 / 6393 / 5571 MB |
| ~4k | 9 / 2 / 1 / 13 | - / 18 / 19 / 20 | - / 18 / 18 / 18 | 18 / 18 / 11 / 16 | 5966 / 6632 / 5810 MB |
| ~5k | - / 0 / 0 / 0 | - / 18 / 17 / 20 | - / 20 / 20 / 20 | - / 11 / 8 / 8 | 6217 / 6884 / 6062 MB |
| ~6k | - / 0 / 0 / 0 | 16 / 7 / 7 / 18 | - / 20 / 20 / 19 | - / 5 / 6 / 8 | 6456 / 7123 / 6301 MB |
| ~8k | - / 0 / 0 / 0 | - / 0 / 0 / 8 | - / 20 / 20 / 20 | - / 3 / 2 / 6 | 6947 / 7614 / 6792 MB |

- What counts is how far the fact is before the question, not how long the prompt is. Up to ~2.5k tokens back, all three
  weight sets find it in 16 or more of 20. A fact near the end is always found, also in an 8k prompt.
- Further back, Orbit (the default) keeps finding it where GPTQ v1 and SVDQ do not. At ~2.9k back (6k middle) it finds 18,
  the other two 7 each (paired sign test: p = 0.003 each). At ~3.5k back (4k start) it finds 13, against 2 and 1
  (p = 0.001 and 0.0005). At ~3.9k back (8k middle) it finds 8, against 0 and 0 (p = 0.008 each). From ~4.4k back
  (5k start) no weight set finds it.
- On the four cells where the original model ran, Orbit is level with it: 17 / 13 / 18 / 16 against 16 / 9 / 16 / 18
  (3k start, 4k start, 6k middle, 4k multi); no difference is significant (p = 0.22 or more). So with Orbit the limit
  looks like the model's own, which also misses about half at ~3.5k back.
- GPTQ v1 and SVDQ are below the original model. At 4k start it finds 9, against 2 and 1 (p = 0.016 and 0.008).
  At 6k middle it finds 16, against 7 and 7 (p = 0.004 each). At 3k start all are level.
- That loss does not come from the cache or the activations. At 4k start, GPTQ v1 scores about the same with fp16 KV (1),
  with fp16 activations (`--no-a8`, 2), as GPTQ v2 (1) and on three older builds of the engine (2 to 3). The official
  code with the GPTQ v1 trunk weights swapped in finds 0 of 11 prompts where bf16 finds 6. With fp16 KV, the whole 4k
  row stays about the same: GPTQ v1 1 / 18 / 17 / 17, SVDQ 1 / 20 / 18 / 10. So it comes from how those two round the
  weights. Orbit also has 4-bit weights, and 4-bit activations, and does not show it. I have not found out why.
- With four similar passphrases, Orbit is level with the others: no difference in the Multi column is significant
  (smallest p = 0.06, against SVDQ at 4k). SVDQ finds 11 there and GPTQ v1 18 (p = 0.039); SVDQ more often returns
  one of the other three.
- GSM8K, first 100 problems, with unrelated filler before the question (`--gsm8k 100`):

  | Filler | GPTQ v1 | SVDQ | Orbit |
  |---|---|---|---|
  | none | 88 | 88 | 85 |
  | ~4k tokens | 88 | 86 | 86 |
  | ~8k tokens | 83 | 79 | 82 |

  SVDQ's drop at 8k is real (9 lost, 0 gained, p = 0.004). GPTQ v1's drop (6 lost, 1 gained, p = 0.125) and the gap
  between the two at 8k (p = 0.29) could be chance. Orbit's drop at 8k (5 lost, 2 gained, p = 0.45) and its gaps to the other two (p = 0.25 or more) could be chance too. bf16 was not run on this test.
- In practice: with the default weights, keep what the model must use within the last ~3k tokens (~2.5k with GPTQ v1
  or SVDQ). Long unrelated text in front costs little up to ~4k tokens and a few points at ~8k.
- Not measured: bf16 on the other cells, the SVDQ or Orbit weights in the official code, another rotation seed for
  Orbit, and whether fitting the GPTQ or SVDQ weights on long prompts would recover their loss.
- Training lengths from the paper (arXiv 2612.06003, Sec 5.1 and Table 3): sequences of up to 2,048 tokens in
  pre-training, up to 5,120 in mid-training, and 16,384 positions in the final fine-tuning, where positions count
  the clean and the noisy copy.

## Mixed-precision engine (`out/flung8b_mix05.eng`)
Measured on an earlier build with fp16 activations. The three mixed engines (mix05, qp, pd) gained nothing, so their files are not published. Each can be rebuilt with the command in its section.

### Recipe
- Generator: `ref/make_recipe.py`, run on CPU with `--quant out/recipes --budgets 0.5,1.0`.
- Inputs, copied into `out/recipes/` so that `golden/quant/` is not written:
  - `golden/quant/layers.jsonl` (sha256 92cded62...b6ce)
  - `golden/quant/matrix_error_proxy.json` (sha256 79d5c4d4...a692)
- `layers.jsonl` holds block results only for blocks 0-8, and only blocks 3, 4, 6 and 8 have positive gain.
- So the 0.5 GB and 1 GB budgets give the same recipe: all four trunk linears of blocks 3, 4, 6 and 8 in W8 (16 matrices, +295 MB).
- `out/flung8b_mix10.eng` is a symlink to mix05.

### Build
`python tools/convert.py models/flung-8b out/flung8b_mix05.eng --gptq golden/quant/gptq --recipe out/recipes/mixed_recipe_0.5gb.json`, CPU only.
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


## Per-row fp8 KV scales (commit fa57d86)
- Each (layer, head, token) row of K and of V is stored as e4m3 codes plus an int8 exponent e.
- e is chosen so the row's absmax times 2^-e lands in (224, 448]; it is clamped to [-24, 7].
- Attention multiplies by 2^e while widening the codes to fp16.
- Cost: 1 byte per 64 B row, +1.6% of fp8 KV.
- No calibration is needed, and a later prompt can never exceed the scale.
- `FLUNG_KV_UNSCALED=1` writes e = 0 (the old unscaled e4m3) for A/B.

## qkv+proj W8 engine (`out/flung8b_qp.eng`, `recipes/qp.json`)
- Build: `python tools/convert.py models/flung-8b out/flung8b_qp.eng --gptq golden/quant/gptq --recipe recipes/qp.json`
- GPTQ W4 with qkv and proj in W8 in every block (68 matrices); 5.49 GB, weights 5439 MB in VRAM.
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

### Long context
- The code word in a 3791-token prompt is recalled at ctx 4096 with fp8 KV, with a peak of 6807 MB.

## proj W8 + late down W8 engine (`out/flung8b_pd.eng`, `recipes/pd.json`)
- Build: `python tools/convert.py models/flung-8b out/flung8b_pd.eng --gptq golden/quant/gptq --recipe recipes/pd.json`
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

### Long context
- The code word in a 3791-token prompt is recalled at ctx 4096 with fp16 KV, with a peak of 7471 MB.

## ZAYA1.5-8B-Diffusion

The second model on the engine: [Zyphra/ZAYA1.5-8B-Diffusion](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion), 40 layers, 16 experts per layer with one
active per token, and a diffusion draft head for self-speculative decoding. RTX 4060 Laptop GPU (8 GB), `out/zaya8b_orbit.eng`
(sha256 `482d49bc...95a1`, 6.00 GB; a second conversion from the committed code gave the same checksum). Design, the quantization
study and every check: [eval/zaya/study.md](eval/zaya/study.md). Logs: `eval/zaya/logs/`.

### What is quantized how

| Part | Share of the weights | Format |
|---|---|---|
| 16 experts per layer (gate/up and down) | 8.0 of 8.8 billion | Orbit W4A4: one rotation for all experts, int4 weights with one scale per row, int4 activations with one scale per token |
| Attention (q, k, v, o) | 0.2 billion | int8 weights in groups of 128, fp16 activations |
| Embedding and output head (tied) | 0.54 billion | int8 |
| Draft output layer / Markov head | 0.54 / 0.13 billion | Orbit W4A4 / fp16 and int8 |
| Router, convolutions, norms | small | fp32 |

Teacher-forced on exam answers against the bf16 model (fake quantization in Python, 1,374 positions; the second number is a second
set of 1,656 positions):

| Variant | Same top token as bf16 | KL |
|---|---|---|
| Everything W4A4, attention included | 87.1% / 85.1% | 0.281 / 0.297 |
| Experts W4A4, attention bf16 | 91.8% / 90.6% | 0.094 / 0.116 |
| **Experts W4A4, attention int8 weights (the engine file)** | 91.4% / 90.3% | 0.104 / 0.100 |
| The same, plus 8-bit activations into the experts' first linear (not built) | 93.3% / 92.0% | 0.078 / 0.079 |

The engine itself against bf16 on 590 answer positions of 32 other texts: 90.2%. The rotation seed alone moves these numbers by about
1.4 points, so differences below that are noise.

### Speed, memory, equality

20 exam prompts (10 GSM8K, 10 HumanEval), 256 new tokens, two alternating rounds; decode speed is (tokens - 1) / decode time.

| | tok/s | ms per forward | tokens per forward |
|---|---|---|---|
| Autoregressive (`--ar`), greedy | 86.3, 86.0 | 11.6 | 1 |
| With drafts, greedy | 153.4, 153.3 | 28.7 | 4.40 |
| Autoregressive, temperature 0.6 / top-p 0.95 | 82.2 | 12.2 | 1 |
| With drafts, temperature 0.6 / top-p 0.95 | 148.9, 149.1 | 30.4 | 4.52 |

- Greedy output with drafts is token for token the autoregressive output: 20 of 20 replies, in both rounds.
- Sampling with drafts is consistent with the distribution of sampling without, within the noise of this test. One prompt, 1,500 seeds each, total variation distance of
  the joint distribution of the first tokens (the last column is two autoregressive runs with different seeds, so it is the noise):

  | First k tokens | drafts vs AR, temperature 1 | AR vs AR | drafts vs AR, 0.6 / 0.95 | AR vs AR |
  |---|---|---|---|---|
  | 1 | 0.041, 0.046 | 0.051 | 0.019, 0.016 | 0.009 |
  | 4 | 0.083, 0.100 | 0.091 | 0.038, 0.025 | 0.023 |
  | 8 | 0.127, 0.137 | 0.135 | 0.038, 0.025 | 0.025 |

- VRAM (nvidia-smi peak): 6406 MiB at `--ctx 4096` (20 prompts, and a 3,000-token prompt); 6568 MiB during the exams at `--ctx 8192`; 6890 MiB at `--ctx 16384` with a 12,000-token prompt, where decode falls to 43.5 tok/s.
- A speculative pass has 24 rows (8 to verify, 16 mask rows) which use about 12 of the 16 experts of each layer, so the expert
  weights are read about 12 times instead of once. That is why a pass with drafts costs 2.5 times a plain one, and the gain is 1.8x and not 4.4x.
- FLUNG is unchanged: `flung_engine` built from `main` and from this branch give identical token ids on 4 prompts with `flung8b_orbit.eng`.

### Exams

`eval/zaya_eval.py`, prompts and scoring of `eval/tasks.py`, the model's chat template with thinking off, speculative decoding,
`--max-new 4096 --ctx 8192`. Replies: `eval/results/zaya_*.jsonl`.

| | Score | Replies at the 4096-token limit | Finished replies right | Mean / median reply | tok/s | Tokens per forward |
|---|---|---|---|---|---|---|
| GSM8K, first 200, greedy | **86.5%** (173) | 31 (7 right) | 166 of 169 | 1547 / 949 tokens | 86.8 | 3.18 |
| HumanEval, 164, greedy | **75.6%** (124) | 17 (1 right) | 123 of 147 | 808 / 247 tokens | 99.2 | 3.72 |
| HumanEval, 164, temperature 0.6 / top-p 0.95, seed 1973 | **77.4%** (127) | 19 | | 1054 tokens | 91.7 | 3.61 |
| GSM8K, first 104 only (stopped for time), temperature 0.6 / top-p 0.95, seed 1973 | 86.5% (90); greedy on the same 104: 89.4% (93) | 15 (3 right) | 87 of 89 | 1530 tokens | 83.9 | 3.18 |

- **The scores depend on the reply budget.** With thinking off the model still deliberates in its reply, and 31 of 200 GSM8K replies
  reach 4096 tokens, most without an answer. Of the GSM8K replies that finish, 98% are right.
- Whole exams run at 87 to 99 tok/s, not the 153 tok/s of the 256-token test: long replies accept fewer drafts (3.2 to 3.7 tokens
  per forward against 4.4), and a forward takes 37 ms instead of 29 as the text grows.

- I have no bf16 scores. The original does not fit this laptop (19 GB), and the lab publishes neither exam.
- With `--max-new 1536` the first 60 GSM8K problems score 73.3%, with 4096 they score 90.0%: the score follows the budget.
  Every GSM8K reply that ended within 1536 tokens was right (70 of 70 in the first 113).
- The long replies are not repetition loops and the chat template is the tokenizer's own. Along three capped replies the bf16
  model picks the engine's next token at 90 to 95% of positions, as on other text. Whether bf16 replies are as long is not known.

## Known gaps
- W4 quality: free-run trajectories diverge from bf16 earlier than the W8 control does.
- FP8 KV scales (per-row, fa57d86) show no measurable parity effect vs unscaled on natalia in any engine tested.
- W4A8 costs 0.07-0.17 pt of teacher-forced agreement on one golden prompt. The task evals show no measurable quality loss.
- Converter peak RSS: 7445 MB with plain reads (GPTQ v1 conversion, re-measured). The earlier mmap version peaked at 11 GB.
