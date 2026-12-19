# ZAYA1.5-8B on the engine: study

## Result

`out/zaya8b_orbit.eng` (6.00 GB; called `zaya_r8.eng` in the logs) runs ZAYA1.5-8B-Diffusion on the RTX 4060 Laptop GPU at 153 tok/s
with the model's self-speculative decoding and 86 tok/s without, with identical greedy output. Experts are Orbit W4A4, attention has
int8 weights. Final speeds, the sampling check and the full exams are in [RESULTS.md](../../RESULTS.md#zaya15-8b-diffusion); this
note has the reference, the quantization study, the design and the checks behind it, in the order I did them.

## Reference

`ref/zaya_ref.py` is a plain-torch forward of ZAYA1.5-8B written from transformers' `modeling_zaya.py`, with the same
bf16 casts: fp32 residual stream, CCA projection (q/k causal conv of kernel 2 then 2, q/k residual paths, value head 1
delayed by one token), QK L2 norm with the per-KV-head `temp`, partial RoPE (64 of 128 dims, theta 5e6), residual scaling
modules, router MLP with the EDA state carried from layer to layer, 17 router classes with the skip expert, balancing
biases in fp32, top-1 probability not renormalized, lm_head tied to the embedding. It is teacher-forced over whole
sequences (no KV cache). Each of the 40 layers is one shard: the layer is read, moved to the GPU in bf16, run on all
sequences (packed; attention and the conv per sequence, router and experts on all tokens at once), and freed. Peak VRAM
2.6 to 4 GB; one pass over 16 texts takes about 70 s on the RTX 4060 Laptop.

### Check against transformers

`tests/test_zaya_ref.py` builds `ZayaForCausalLM` (transformers 5.x, sdpa attention, bf16) from the real config cut to 2
and to 3 layers, loads the real weights of those layers plus embedding, input scale/bias and final norm, and runs a 30-token
chat prompt (the template with a GSM8K-style question, cut to its first 30 tokens). The same 30 tokens go through `zaya_ref.run(..., n_layers=2|3)`.

```
python tests/test_zaya_ref.py
```

| Layers | max abs diff of logits | mean abs diff | argmax equal | largest |logit| |
|---|---|---|---|---|
| 2 | 0.0 | 0.0 | 30 / 30 | 61.0 |
| 3 | 0.0 | 0.0 | 30 / 30 | 60.25 |

The logits are bit-identical. `balancing_biases` stays fp32 in the transformers model.

### Reference outputs

16 fixed texts: GSM8K test problems 0-7 and HumanEval problems 0-7. Each is the chat template of the model
(`chat_template.jinja`, one user message = the question or the HumanEval prompt as is, generation prompt added, default
thinking mode `hybrid`, so the prompt ends in `<|im_start|>assistant\n<think>`), then the dataset's reference answer
(GSM8K `answer`, HumanEval `canonical_solution`). Prompt and answer are tokenized separately (no special tokens added; the
template has its own `<bos>`) and joined, so the answer starts at a clean token boundary. Lengths are 88 to 282 tokens
(2973 in all), shorter than I expected; 1374 positions predict an answer token.

```
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python ref/zaya_ref.py texts --out out/zaya_ref
python ref/zaya_ref.py study --texts out/zaya_ref/texts.jsonl --out out/zaya_ref --variants none,A,B,C,D,E,F,G
```

Files in `out/zaya_ref/` (not in git; the small result files are copied to `eval/zaya/`):

- `texts.jsonl`: one line per text, `src`, `idx`, `ids`, `answer_start` (index of the first answer token).
- `ref_bf16.npz`: per position, all texts concatenated in order: `argmax` (int32), `top1` (the largest logit), `lse`
  (log-sum-exp of the logits), and `lens`. With these, agreement and the log-prob of any token under bf16 can be checked
  without rerunning.
- `ref_bf16_last8.npy`: the full logits of the last 8 positions of each text, [16, 8, 262272] fp32 (bf16 values).
- `texts_8.jsonl`, `texts_8_ref_bf16.npz`, `texts_8_ref_bf16_last8.npy`: the same for problems 8-15 of each dataset,
  used only to confirm the quantization ranking.

### Logits of one sequence

```
python ref/zaya_ref.py logits --ids FILE --quant A --out X.npy   # or --quant none
```

`FILE` holds one line of space-separated token ids; `X.npy` is fp32 [T, 262272], every position, for the chosen variant.

## Fake quantization

### Method

For a linear y = W x with K inputs: x' = Pi x (`orbit.rotate(x, *orbit.rpbh(K))`, Hadamard block = largest power of two
dividing K, so one block of 2048 or 1024), W' = W Pi^T, and y = Q(x') Q(W')^T computed in fp32, cast to bf16.

- abits 4: weights on the int4 midrise grid, one scale per row (`quant_rows(W', 4, "uniform")`); activations on the same
  grid, one scale per token.
- abits 8: activations int8 absmax per token (`quant_rows(x', 8, "absmax")`); weights the 4-bit Lloyd-Max codebook per
  row (`quant_rows(W', 4, "lloyd")`).
- W8A8 (row W8 below, not in the engine yet): int8 absmax weights per row and int8 absmax activations per token, after
  the same rotation.

Plan A: the 16 experts' `gate_up_proj` and `down_proj`, and attention `q_proj`, `k_proj`, `v_proj_current`,
`v_proj_delayed` (one input) and `o_proj` (K = 1024) at W4A4. Router, convolutions, norms and residual scales stay as in
bf16. Embedding int8 per row (absmax / 127, round to nearest); lm_head (the same matrix) int8 asymmetric RTN in groups of
128 along K (`quantize_rtn(w, 8)` + `dequant` of `tools/convert.py`) with fp16 activations. Everything not quantized keeps
the bf16 reference math, so the numbers measure the quantization only.

All variants run in the same pass as bf16 (one read of each layer, one fp32 residual and router state per variant), so the
KL is exact. Measured at the 1374 answer positions (positions whose next token is an answer token): top-1 agreement with
bf16 and mean KL(bf16 || variant) over the full vocabulary. Routing flips: share of (token, layer) pairs, over all 2973
positions and 40 layers (118 680), where the chosen router class (argmax of the biased probabilities, the skip class
included) differs from bf16.

### Results

Run commands (results in `eval/zaya/study_<texts>_<variants>.json`):

1. `python ref/zaya_ref.py study --texts out/zaya_ref/texts.jsonl --out out/zaya_ref --variants none,A,B,C,D,E,F,G`
2. `... --texts out/zaya_ref/texts.jsonl --variants none,Hq,Hv,Ho,Hqkv`
3. `... --texts out/zaya_ref/texts.jsonl --variants none,Cg,A2,A3,C2,G2`
4. `... --texts out/zaya_ref/texts.jsonl --variants none,Hvo,W8`
5. `... --texts out/zaya_ref/texts.jsonl --variants none,W8g,W8s2`
6. `... --texts out/zaya_ref/texts.jsonl --variants none,R8,R8e`
7. `... --texts out/zaya_ref/texts_8.jsonl --variants none,A,B,C,G,Cg`
8. `... --texts out/zaya_ref/texts_8.jsonl --variants none,W8,W8g,Hvo`
9. `... --texts out/zaya_ref/texts_8.jsonl --variants none,R8,R8e`

R8 is attention with int8 weights, asymmetric round-to-nearest in groups of 128 along K (`quantize_rtn(w, 8)` + `dequant`),
no rotation, activations cast to fp16; everything else as A. R8e is R8 with the embedding in bf16.

Fixed set (16 texts, 1374 answer positions):

| Variant | What | Agreement | KL | GSM8K agr / KL | HumanEval agr / KL | Routing flips | Run |
|---|---|---|---|---|---|---|---|
| A | plan | 87.12% | 0.281 | 84.8% / 0.337 | 92.3% / 0.155 | 8.58% | 1 |
| B | A, attention bf16 | 91.78% | 0.094 | 91.2% / 0.108 | 93.1% / 0.064 | 4.81% | 1 |
| C | A, attention abits 8 | 88.79% | 0.201 | 86.8% / 0.238 | 93.3% / 0.116 | 6.86% | 1 |
| D | A, expert down_proj abits 8 | 87.34% | 0.263 | 85.2% / 0.309 | 92.3% / 0.159 | 8.33% | 1 |
| E | A, second rotation on down_proj | 88.43% | 0.256 | 86.4% / 0.298 | 93.1% / 0.160 | 8.50% | 1 |
| F | A, lm_head W4A4 | 84.93% | 0.335 | 81.9% / 0.393 | 91.9% / 0.203 | 8.58% | 1 |
| G | A, every linear abits 8 | 90.68% | 0.135 | 88.8% / 0.167 | 95.0% / 0.062 | 5.74% | 1 |
| Hq | A, q/k bf16 | 87.77% | 0.246 | 85.4% / 0.303 | 93.3% / 0.116 | 8.24% | 2 |
| Hv | A, v (current and delayed) bf16 | 88.43% | 0.208 | 87.2% / 0.238 | 91.2% / 0.140 | 7.58% | 2 |
| Ho | A, o_proj bf16 | 90.25% | 0.172 | 89.4% / 0.198 | 92.1% / 0.112 | 6.39% | 2 |
| Hqkv | A, q/k/v bf16 (o_proj W4A4) | 88.72% | 0.190 | 87.2% / 0.215 | 92.1% / 0.134 | 7.29% | 2 |
| Hvo | A, v and o_proj bf16 | 89.59% | 0.126 | 88.2% / 0.149 | 92.8% / 0.074 | 5.32% | 4 |
| Cg | A, attention and gate_up abits 8 | 89.96% | 0.148 | 87.9% / 0.180 | 94.7% / 0.075 | 6.07% | 3 |
| W8 | A, attention W8A8 | 91.70% | 0.099 | 91.5% / 0.113 | 92.1% / 0.068 | 4.81% | 4 |
| W8s2 | W8, rotation seed 2 | 90.32% | 0.108 | 89.3% / 0.118 | 92.6% / 0.084 | 4.91% | 5 |
| W8g | A, attention W8A8, gate_up abits 8 | 93.30% | 0.078 | 92.6% / 0.094 | 95.0% / 0.041 | 3.96% | 5 |
| R8 | A, attention int8 RTN g128 weights, fp16 activations | 91.41% | 0.104 | 90.0% / 0.128 | 94.7% / 0.048 | 4.88% | 6 |
| R8e | R8, embedding bf16 | 92.07% | 0.094 | 91.4% / 0.107 | 93.5% / 0.064 | 4.83% | 6 |
| A2 | A, rotation seed 2 | 86.32% | 0.279 | 83.9% / 0.335 | 91.9% / 0.150 | 8.63% | 3 |
| A3 | A, rotation seed 3 | 85.74% | 0.287 | 83.1% / 0.341 | 91.9% / 0.164 | 8.64% | 3 |
| C2 | C, rotation seed 2 | 89.23% | 0.173 | 87.0% / 0.202 | 94.3% / 0.108 | 6.76% | 3 |
| G2 | G, rotation seed 2 | 90.10% | 0.146 | 88.1% / 0.182 | 94.7% / 0.065 | 5.94% | 3 |

Second set (GSM8K and HumanEval problems 8-15, 1656 answer positions), to check the ranking:

| Variant | Agreement | KL | Routing flips | Run |
|---|---|---|---|---|
| A | 85.14% | 0.297 | 9.11% | 7 |
| B | 90.58% | 0.116 | 4.97% | 7 |
| C | 87.98% | 0.181 | 6.98% | 7 |
| G | 89.73% | 0.149 | 6.15% | 7 |
| Cg | 88.95% | 0.163 | 6.53% | 7 |
| Hvo | 90.28% | 0.126 | 5.61% | 8 |
| W8 | 90.10% | 0.124 | 5.09% | 8 |
| W8g | 92.03% | 0.079 | 4.28% | 8 |
| R8 | 90.34% | 0.100 | 5.09% | 9 |
| R8e | 90.58% | 0.097 | 5.03% | 9 |

Excess kurtosis of the rotated inputs, bf16 path, pooled over all tokens of the 16 texts (z = x' sqrt(K) / |x'| per
token; a Gaussian gives 0, and 0.63% of |z| > 2.73, the edge of the 4-bit Lloyd-Max codebook):

| Input of | layer 0 | layer 20 | layer 39 |
|---|---|---|---|
| q/k/v (K 2048) | -0.05 (0.59%) | -0.07 (0.59%) | 0.04 (0.68%) |
| o_proj (K 1024) | 0.17 (0.77%) | -0.02 (0.61%) | -0.03 (0.56%) |
| expert gate_up (K 2048) | 0.01 (0.63%) | -0.09 (0.59%) | 0.05 (0.69%) |
| expert down (K 2048) | -0.20 (0.43%) | -0.04 (0.59%) | -0.11 (0.53%) |
| expert down, two rotations | -0.00 (0.63%) | 0.01 (0.64%) | -0.01 (0.62%) |
| lm_head (after the final norm) | 0.01 (0.63%), one value | | |

### What the numbers say

- After one rotation every input is close to Gaussian (|excess kurtosis| <= 0.2); there is no outlier channel left as
  there was on FLUNG's mlp.2. The loss is the int4 noise itself, not a badly fitted grid.
- The noise from the rotation seed alone is about 1.4 points of agreement and 0.01 of KL (A, A2, A3: 85.7 to 87.1%, KL
  0.279 to 0.287; C and C2 differ by 0.03 KL). KL is the steadier measure; I rank by it.
- Attention is the most sensitive part. With attention in bf16 (B) the KL falls from 0.28 to 0.09 and routing flips
  halve, although attention is only about 29% of the linear work per token (5.2 M of 17.8 M multiply-adds). Within
  attention, o_proj matters most, then v, then q/k (Ho 0.172, Hv 0.208, Hq 0.246). The value path has only 2 heads of
  128, each shared by 4 query heads.
- Attention with 8-bit weights is as good as bf16 attention, with or without the rotation: W8 (rotated W8A8) 0.099 to
  0.124, R8 (int8 RTN g128 weights, fp16 activations) 0.104, B (bf16 attention) 0.094 to 0.116. Attention at abits 8 with 4-bit Lloyd-Max
  weights (C) is only half way (0.17 to 0.20): at this size the 4-bit weights of attention are a large part of the error.
- Expert down_proj: abits 8 (D) or a second rotation (E) change the KL by 0.02 to 0.03, at the edge of the seed noise;
  as expected from the kurtosis, the input of down_proj is already Gaussian after one rotation of 2048.
- Expert gate_up at abits 8 on top of C (Cg) takes the KL from 0.20 to 0.15; down_proj at abits 8 as well (G) adds a
  little more (0.013 on both text sets).
- The int8 per-row embedding costs 0.003 to 0.01 of KL (R8 0.104 / 0.100 against R8e 0.094 / 0.097), at the level of
  the seed noise.
- The best variant measured is W8g, attention W8A8 and expert gate_up at abits 8: KL 0.078 and 0.079 on the two text
  sets, agreement 93.3% and 92.0%, routing flips 4.0% and 4.3%.
- lm_head W4A4 (F) costs 2 points of agreement and 0.05 of KL against the int8 head: keep the int8 head.
- GSM8K answers lose more than HumanEval answers in every variant (KL 1.5 to 2.7 times as high).

### Recommendation

R8 for the engine: experts W4A4 with one rotation (gate_up and down), attention with int8 RTN weights in groups of 128
and fp16 activations, int8 per-row embedding, int8 RTN lm_head.

- It removes about two thirds of A's loss (KL 0.28 to 0.10, agreement 87.1% to 91.4%, routing flips 8.6% to 4.9%; on
  the second set 0.30 to 0.10, 85.1% to 90.3%) and is within the noise of bf16 attention.
- Attention is about 29% of the multiply-adds per token, so 8-bit attention weights cost much less time than abits 8
  everywhere (G is worse anyway: 0.135). The attention weights grow from about 105 MB to about 210 MB over 40 layers.
- R8 needs neither a rotation nor activation quantization in the attention, and it is level with the rotated W8A8 (W8).
- Not worth it: a second rotation or abits 8 on down_proj (D, E), and the int4 lm_head (F).
- If the exams later show a gap to bf16, the next step is expert gate_up at abits 8 (W8g: KL 0.078). It costs more time
  than the attention change, since gate_up is 47% of the multiply-adds per token (abits 8 runs about 30% slower).

Caveats: 16 + 16 short texts (3030 answer positions), teacher-forced, one rotation seed for most rows; differences below
about 0.02 of KL or 1.5 points of agreement are within the seed noise.

## Engine

### File

`tools/convert_zaya.py MODEL_DIR OUT.eng` writes the engine's usual file (`FLUNGENG` v1: JSON header, then aligned
tensors) with `config.model = "zaya"`. CPU only, one layer at a time from the safetensors shards (the tensor names are
found by scanning the shard headers). It follows the R8 recommendation above.

| Tensor | Format |
|---|---|
| embedding (input of every token) | int8 per row, absmax / 127 |
| `layers.L.qkv` (rows q 1024, k 256, v_current 128, v_delayed 128; K 2048) and `layers.L.o` (K 1024) | int8 asymmetric RTN, groups of 128 along K, fp16 activations (the `gemm.cu` kernels of the FLUNG head); `--attn orbit4` gives Orbit W4A4 instead |
| `layers.L.eE.gate_up` (16 experts, gate and up rows paired for the fused GLU) and `layers.L.eE.down` | Orbit W4A4, one rotation for K 2048 shared by all experts of all layers |
| router (down projection 2048 to 256 with bias and EDA scale, RMSNorm, two 256 x 256 layers, 17 outputs, balancing biases), CCA convolutions, norms, residual scales, QK temp | fp32 |
| lm_head (tied embedding, 262272 x 2048) | int8 RTN g128, fp16 activations |
| draft output layer (`diffusion_output_layer`, 262272 x 2048) | Orbit W4A4 |
| Markov head w1 [262272, 256] and w2 [256, 262272] | fp16 rows; int8 with one scale per output column |

`out/zaya8b_orbit.eng` is 6.00 GB; conversion took 325 s on the laptop's CPU with a peak RSS of 6.26 GB (from
`getrusage`, printed by the converter; `logs/convert_r8.log`). The W4A4-attention file is 5.89 GB.

`tests/zaya_check_convert.py MODEL_DIR ENGINE_FILE LAYER` reads one layer back, undoes the packing, the GLU pairing and the
rotation, and compares with the checkpoint (layer 7 of `out/zaya8b_orbit.eng`: relative error 0.107 for the W4A4 expert linears, as expected
for the 4-bit grid on Gaussian rows; 0.006 for the int8 attention; router and convolution weights exact; embedding 0.023;
logs/check_convert_r8.log).

### Forward

One forward takes up to 128 rows. Each row carries its token, position, KV-cache slot, where to find the two tokens before
it (a row of the same pass or the saved state of the committed sequence; the convolutions and the delayed value need
them) and the range of keys it sees. Per layer:

1. RMSNorm, qkv projection.
2. CCA convolutions (`gconv_kernel`: depthwise then grouped, kernel 2 each; one warp per output channel holds its 256
   weights in registers and loops over the rows).
3. The rest of CCA, one block per row: q and k residual paths, QK norm with temp, partial NeoX rope (64 of 128 dims) from
   a table, K/V cache writes (value head 0 from v_current of this token, head 1 from v_delayed of the token before).
4. Attention, one block per row and query head, online softmax over the visible keys.
5. o projection, residual scaling, RMSNorm.
6. Router: down projection (one warp per output), then one block per row for norm, MLP, softmax, biases and top-1.
7. Experts. The rows' experts go to the host (one sync per layer). The activations are rotated and quantized once, since
   all experts share the rotation; each expert in use runs the Orbit GEMM, each row takes its expert's output times the
   router probability (zero for the skip class), and the second residual scaling adds it.

The Orbit GEMMs got a row count, so a pass with 1 or 24 rows computes only the m16 tiles that hold rows (FLUNG calls keep
all 128). Teacher-forced logits for up to 128 tokens: `build/zaya_engine FILE --score OUT.f32 < IDS`.

### Speculative decoding

The checkpoint's own single-forward scheme (`single_forward_config`: block 16, `dspark_markov`, mask token 4). One pass
holds the token just decided and K = 7 drafts (causal rows, their K/V go into the cache) and a canvas of 16 mask rows at
the positions after the decided token. The canvas rows see the committed cache up to the decided token and each other,
never the drafts, and their K/V is not kept. The verify rows give the target's tokens: greedy accepts drafts while they
equal the argmax; with temperature and top-p, block verification (Sun et al. 2024) decides how many to keep and samples
the next token. After a accepted drafts, the committed state (the last two tokens' projections for the convolutions) is
taken from the pass's rows, and the next drafts come from the canvas rows a+1 .. a+7: draft output layer plus the Markov
term w1[previous token] @ w2, scaled by 1 / 0.6, as a chain of argmax (or samples) starting from the new token.
Prefill runs in chunks of 112 rows; the last chunk carries the canvas, so decoding starts with drafts.

### Checks

All on the laptop (RTX 4060 Laptop, 8 GB), `out/zaya8b_orbit.eng`, logs in `eval/zaya/logs/`.

| Check | Command | Result |
|---|---|---|
| Engine vs Python R8 fake quantization, 128 tokens teacher-forced (a prompt and the engine's own reply) | engine `--score`, `ref/zaya_ref.py logits --quant R8`, `tests/zaya_parity.py` on `logs/par.ids` (`batch1.log`) | same top-1 93.8%, mean KL 0.066 |
| the same, engine vs bf16 / Python R8 vs bf16 | same | 92.2%, KL 0.088 / 93.8%, KL 0.092 |
| W4A4-attention file vs Python A (same 128 tokens) | the same with `--quant A` (`parity.log`) | 85.2%, KL 0.15; engine vs bf16 KL 0.25, Python A vs bf16 KL 0.29 |
| Greedy speculative == autoregressive, 20 exam prompts x 256 tokens | `tests/zaya_spec_check.sh out/zaya8b_orbit.eng eval/zaya/logs/check20.ids 256` | 20 / 20 identical |
| Sampling: same seed twice; temperature 1e-3 against greedy, 10 prompts x 128 | `tests/zaya_sample_check.sh out/zaya8b_orbit.eng eval/zaya/logs/check10.ids 128` | 10 / 10, 10 / 10 |
| Converter round trip, layer 7 | `tests/zaya_check_convert.py models/zaya out/zaya8b_orbit.eng 7` | as above |
| Orbit GEMM at 4096 x 2048, 2048 x 2048, 2048 x 1024 | `tests/make_orbit_case.py` + `build/test_orbit` | rel 9e-8 against the emulation |
| FLUNG unchanged | 4 prompts, `flung_engine` built from main vs from this tree, `flung8b_orbit.eng` (`flung_check.log`) | identical ids |

The engine and the Python fake quantization do not round in the same places (fp16 activations and accumulation, the
order of the sums), so they differ by about as much as each differs from bf16, at positions where the top two logits are
close.

### Speed and memory

Interleaved runs of the two binaries, 20 exam prompts (10 GSM8K, 10 HumanEval) x 256 new tokens, greedy (`tests/zaya_spec_check.sh`, `batch1.log`):

| | ms per forward | tokens per forward | tok/s |
|---|---|---|---|
| autoregressive | 11.6 | 1 | 86 |
| speculative, 7 drafts | 28.7 | 4.40 | 154 |

Final binary (`batch2.log`): the same 20 prompts identical, AR 86.1 tok/s, speculative 153.5 tok/s. Number of drafts:
4 drafts 135.9 tok/s (3.57 tokens per forward, 26.2 ms), 7 drafts 153.5 (4.40, 28.7 ms), 10 drafts 153.2 (4.70, 30.7 ms);
7 stays the default.

Decode tok/s is (tokens - 1) / decode time, prefill excluded. A speculative pass has 24 rows (8 verify + 16 canvas) that
use about 12 of the 16 experts in each layer, so the expert weights are read about 12 times instead of once; with
`ZAYA_PROFILE=1` the experts are 13.8 of the 29.5 ms, the int8 head 4.4 ms, the draft output layer 1.4 ms and the
Markov chain 2.4 ms. In the autoregressive pass the int8 head (537 MB) is 3.8 of 11.7 ms.

VRAM, nvidia-smi peak sampled every 100 ms (`batch1.log`): 6406 MiB with `--ctx 4096` and a 3000-token prompt;
6890 MiB with `--ctx 16384` and a 12000-token prompt (prefill 15.3 s, decode 43.5 tok/s at that length: the attention
kernel reads the keys once per query head and is slow at long context). The KV cache costs 40 KB per token.

### Exams

The full exams on the final setting are in [RESULTS.md](../../RESULTS.md#exams). What follows is how the setting was chosen.

`eval/zaya_eval.py`: GSM8K and HumanEval prompts and scoring of `eval/tasks.py`, the model's chat template with thinking
off (`enable_thinking=False`, so the prompt ends in `<|im_start|>assistant\n<think></think>\n\n`), max-new 1536, ctx
4096, speculative decoding with 7 drafts, `out/zaya8b_orbit.eng`. Results of these first runs in `eval/zaya/first60/`. To decide between
settings I used the first 60 problems of each.

| First 60 | greedy | temperature 0.6, top-p 0.95, seed 1973 |
|---|---|---|
| GSM8K | 73.3% (44), 17 replies hit max-new | 70.0% (42), 20 hit max-new |
| HumanEval pass@1 | 78.3% (47), 6 hit max-new | 86.7% (52), 5 hit max-new |
| decode tok/s, tokens per forward (GSM8K / HumanEval) | 104 / 132, 3.35 / 4.25 | 97 / 126, 3.30 / 4.25 |
| mean reply (GSM8K / HumanEval) | 794 / 326 tokens | 881 / 324 tokens |

Greedy GSM8K over the first 113 problems: 69.0%, 43 replies capped. Every greedy GSM8K reply that ended before the cap is
right (43 of 43 in the first 60, 70 of 70 in the first 113); almost every capped one is wrong (1 of 17). So the GSM8K
score at 1536 tokens measures the length of the replies, not the arithmetic.

With a larger budget (`batch2.log`): the capped greedy replies of the first 60 again, `--max-new 4096 --ctx 8192`.
GSM8K: 11 of the 17 now right, 8 still reach 4096 tokens (mean 3259 tokens, 81 tok/s, 3.07 tokens per forward); first-60
score 54 / 60 = 90.0%. HumanEval: 3 of the 6 finish, 2 of them pass; first-60 score 49 / 60 = 81.7%. For the full runs I
would use greedy with max-new 4096 and ctx 8192 (VRAM stays under 7 GB; peak 6886 MB from the engine).

Why so long: no repetition loops (I checked how much of the last 1500 characters repeats earlier text: at most 11%).
With thinking off the model still deliberates in the reply ("We are given... Interpretation... But wait..."), and in 8
of the 60 it closes a `</think>` of its own before the answer. Sampling at the card's setting does not shorten it (mean
881 tokens, 20 capped). To see whether this is the model or the quantization, I teacher-forced three capped replies (first
500 tokens) through the bf16 reference: bf16's argmax equals the engine's next token at 92.2%, 89.8% and 94.8% of the
positions, the same agreement as on the study texts, so bf16 would write in the same way along these replies. In two
of the three, bf16's first token differs from the engine's ("Let"), so a bf16 reply would take another path from the
start, and I cannot say from this how long it would be.

### How to run

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build zaya_engine
python tools/convert_zaya.py MODEL_DIR out/zaya8b_orbit.eng          # CPU, ~6 GB RAM, ~5.5 min
tools/zaya "What is 17 * 23?"                                    # chat (models/zaya -> the checkpoint, for the tokenizer)
build/zaya_engine out/zaya8b_orbit.eng [--ar] [--temperature 0.6 --top-p 0.95 --seed 1973] < IDS   # one prompt of ids per line, JSON out
python eval/zaya_eval.py --task gsm8k --out R.jsonl --engine out/zaya8b_orbit.eng [--n 60] [--max-new 4096 --ctx 8192]
tests/zaya_spec_check.sh out/zaya8b_orbit.eng IDS 256
tests/zaya_sample_check.sh out/zaya8b_orbit.eng IDS 128
python tests/zaya_check_convert.py MODEL_DIR out/zaya8b_orbit.eng 7
python tests/test_zaya_ref.py                                    # reference vs transformers, 2 and 3 layers (GPU)
```

### Differences from the reference code and from Orbit

- The engine has its own CCA, router and speculative pass written from `modeling_zaya.py` and the checkpoint's
  single-forward config; nothing of it runs transformers or vLLM. The bf16 reference and the fake quantization are the
  Python side (`ref/zaya_ref.py`).
- Orbit as in this repo (`ORBITQUANT.md`): one fixed random rotation per input width (permutation, signs, Hadamard block),
  int4 midrise grid with one scale per row from the RMS, activations int4 per token, no calibration and no learned rotation.
  Here only the experts and the draft output layer use it; attention, head and embedding are int8, the router and the
  convolutions fp32. The experts of a layer share one rotation, so the activations are rotated and quantized once for
  all of them.
- The draft output layer is quantized (Orbit W4A4) and the Markov head's w2 is int8; both only change which drafts are
  proposed, never the output of greedy decoding.

### Sampling with drafts: the distribution

The two self-checks above do not show that sampled speculative decoding has the right distribution. For that I ran one prompt
(`logs/check20.ids`, line 1) with 1,500 seeds, 8 new tokens, three times: with drafts, and twice autoregressive with other seeds
(a test build that adds 1 to the seed after every prompt). The total variation distance between the joint distribution of the first
k tokens with drafts and without is the same as between the two autoregressive runs, at temperature 1 / top-p 1 (188 and 183
distinct replies) and at 0.6 / 0.95 (6 distinct replies). Table: [RESULTS.md](../../RESULTS.md#speed-memory-equality).

### Ideas for the next round

- A one-row forward that groups rows by expert in a single GEMM launch and fuses the CCA steps: in a trial build this took the
  autoregressive pass from 11.6 to 8.7 ms (114 tok/s), which would also help the first pass after a prompt.
- int8 attention with one scale per row and an int8 draft output layer: 0.4 GB smaller file, 0.7 GB less VRAM in a trial
  build, and slightly more drafts accepted.
- Conversion on the GPU (about 30 s instead of 5.5 min).

### Not done, or not checked

- A bf16 exam baseline; see below.
- bf16 generation for the exam prompts (the reference has no KV cache; one layer at a time over 40 layers per token would
  take hours).
- Long context beyond 12000 tokens; the attention kernel is simple and slow there.
- Faster speculative passes: the experts dominate (12 of 16 read per layer). Fewer canvas rows or grouping the rows by
  expert would not reduce the weight reads; a W4A4 head (study variant F) would cost accuracy.

