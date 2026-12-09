# flung_infer_engine — plan (draft, 2026-12-08)

Target: NVIDIA RTX 4060, 8 GB VRAM (sm_89), i7-13700H, 16 GB RAM. Model: black-forest-labs/flung-8b
(downloading to `models/flung-8b/`, resumable: `models/flung-8b/fetch.sh`, log `fetch.log`).
nvcc 13.5 is available at `~/Workspace/relay/toolchain/env/bin/nvcc`.

## What the model is (from modeling_flung.py / generation_flung.py)
- Not autoregressive. Semi-AR *flow* model: prompt is prefilled into a KV cache in 128-token
  blocks; each reply block starts as Gaussian noise in a 3584-d embedding space and is denoised
  64 steps (t 1 -> 0.01, SDE backtrack + fresh noise, self-conditioning, flow-map Euler jump),
  early stop when argmax is unchanged 4 steps (~26.7 forwards/block = 4.8 tok/fwd).
  Committed block is re-run at t=0 and appended to the cache.
- Trunk: 34 FLUX-style adaLN blocks, d=3584, 56 heads x 64 (full MHA, no GQA), QK-RMSNorm,
  1-D RoPE theta 1e4, SwiGLU hidden 9600, no biases. Bidirectional inside the block.
- Params: trunk linears 5.26B, adaLN modulation 2.62B, embed table 0.545B, output head 0.545B,
  misc ~0.06B = 9.0B. bf16 = 18 GB -> does not fit; quantization is mandatory.

## Lossless wins (do first, exact vs reference)
1. **Modulation is a function of t only.** In sampling, t and t_ref are the same scalar for all
   128 tokens and come from a fixed grid (the SDE backtrack level s is deterministic from t,t_next).
   Precompute time_embed/ref_time_embed/mod1/mod2 for every grid step (+ t=0 for clean passes)
   into a table: removes 2.62B params (29%) from the GPU and ~0.67 TFLOP/step the reference wastes
   by running modulation per token. Table: steps x 34 x 6 x 3584 fp16 ~ 94 MB for 64 steps.
2. **Sparse clean estimate.** expected_state = softmax(top_p(logits/0.3)) @ normalize(E) is a
   [128 x 152k] x [152k x 3584] GEMM per step; at T=0.3, p=0.9 only a handful of tokens survive.
   Gather the kept rows instead. Pre-normalize E once.
3. CUDA graph per step (shape is fixed: 128 tokens; past KV padded to capacity + mask).

## Cost model (per denoise step, 128 tokens)
- ~1.35 TFLOP trunk + 0.14 TFLOP head. Weight bytes at 4-bit ~3 GB -> 12 ms at 256 GB/s.
  => **compute-bound**, not bandwidth-bound. Weight-only quant buys memory, not speed;
  speed needs tensor-core GEMMs at M=128 (fused dequant, Marlin-style) or W8A8 / FP8 (sm_89 has FP8).
- KV cache: 34 x 2 x 3584 x 2 B = 487 KB/token fp16. 4k context = 2 GB. FP8 KV halves it.

## Memory budget (8 GB, ~7.3 usable)
| part | format | GB |
|---|---|---|
| trunk 5.26B | W4 g128 (AWQ/GPTQ) | ~2.9 |
| output head 0.545B | W8 | ~0.55 |
| embed table (normalized) | fp16 (or W8) | 1.09 (0.55) |
| modulation table | fp16 | 0.1 |
| KV 4k ctx | fp16 / fp8 | 2.0 / 1.0 |
| activations + workspace | | ~0.5 |
Alternative if quality demands it: W8 trunk (5.3 GB) + fp8 KV + 2k ctx — tight, measure.

## Quality gate
Golden reference = bf16 HF model, fixed seed 1973, default sampler. Laptop cannot hold bf16
(18 GB); run it on the Mac mini (24 GB) or a server. Gates for every engine change:
per-step logits cosine / top-1 agreement vs reference on fixed (x_t, t) inputs, then
GSM8K-200 + HumanEval within 1 pt of bf16, plus tok/s and nfe/block.

## Work split
- **Engine**: the engine — converter (precomputed modulation, normalized embed, quantized weights)
  and the C++/CUDA runtime (quantized GEMM, attention + KV cache, fused ops, GPU sampler, CUDA graphs).
  Source of truth: git repo on the owner's Mac, synced here with rsync.
- **Reference and quality**: reference + quality — PyTorch env here, bf16 reference by streaming layers through the
  GPU (laptop cannot hold 18 GB), golden per-layer/per-step dumps with the noise recorded,
  fake-quant sensitivity study (RTN vs AWQ/GPTQ, W4A16 vs W4A8, KV fp8), GSM8K/HumanEval subset
  eval harness and nfe/block tracking. Drops go to `golden/` and `eval/` with a README.

Language: C++/CUDA runtime (no PyTorch at inference), Python only offline (convert, eval).

## Engine weight format (v1, written by `tools/convert.py`, read by `src/engine.cu`)
File: `b"FLUNGENG"`, u32 version=1, u32 header_len, header JSON (utf-8), zero pad to 4096; then tensor
data, each at `data_start + offset`, offsets 256-aligned, `data_start = ceil((16 + header_len)/4096)*4096`.
Header: `config` (d_model, depth, n_heads, vocab_size, embed_scale, rope_theta, time_embed_dim),
`linears` {name: {bits, N, K, group=128}}, `tensors` {name: {dtype u8|f16|f32|f64, shape, offset, nbytes}}.
Reader with numpy: `tools/check_convert.py` class `Engine`; unpacking: `convert.unpack_frags`.

| tensor | dtype / shape | content |
|---|---|---|
| `embed` | f16 [V, 3584] | `normalize(E, dim=-1) * 1.2` (clean state and clean-estimate table) |
| `self_cond_proj.*`, bias f32 [3584] | linear N=3584 K=7168 | input = `[x_t | self_cond]` |
| `blocks.i.{attn.qkv, attn.proj, mlp.0, mlp.2}` | linears | original row order (qkv = q,k,v each [56 heads x 64]; mlp.0 = [gate 9600 | up 9600]) |
| `blocks.i.q_norm`, `k_norm` | f32 [64] | QK-RMSNorm scales |
| `output_head.proj` + `output_head.bias` f32 [V] | linear N=V K=3584 | |
| `mod.s{32,64}` | f16 [steps, 34, 6, 3584] | row i: `mod1(c) ++ mod2(c)` = shift1, scale1, gate1, shift2, scale2, gate2, with `c = time_embed(s_i) + ref_time_embed(t_next_i)` |
| `mod.clean` | f16 [1, 34, 6, 3584] | same with `c = time_embed(0)` (prefill and commit passes) |
| `sched.s{32,64}` | f64 [steps, 5] | t, s (backtracked sigma), t_next, a, std of `sde_backtrack` (exact Python arithmetic) |

Dropped: `mod1/mod2/time_embed/ref_time_embed` weights (folded into `mod.*`), `flow_velocity_head`
(only read on the Euler branch, which needs `t_next <= 0.001`; the grid ends at 0.01), raw `embed_table`.

Linear `L` (bits 4|8 quantized, 16 = fp16 passthrough):
- `L.qweight` u8: fragment-packed. Units of 32 output cols x 32 k, ordered `[N/32][K/32][lane 32][bits words of 4 B]`.
  For lane (g = lane/4, tq = lane%4), fragment f = ks*4 + nf (ks 0..1, nf 0..3) holds column `nf*8 + g` and
  k = `ks*16 + tq*2 + {0, 1, 8, 9}` (b0..b3 of the mma.m16n8k16 B fragment).
  bits 16: word 2f = (b0,b1), 2f+1 = (b2,b3) as half2. bits 8: word f = bytes b0..b3.
  bits 4: word w holds fragments 2w, 2w+1 with nibbles (low first) `b0f0 b2f0 b0f1 b2f1 b1f0 b3f0 b1f1 b3f1`.
- `L.scale`, `L.min`: f16 [K/128, N]; weight = `q * scale + min` (asymmetric, q unsigned).
- Default bits: trunk linears 4 (RTN), `output_head.proj` and `self_cond_proj` 8. Override with
  `--recipe recipe.json` ({name or regex: 4|8|16}); the GPTQ codes via `--gptq golden/quant/gptq`
  (`(q - zero) * scale` is stored as `q * scale + min` with `min = -zero * scale` in fp16).
