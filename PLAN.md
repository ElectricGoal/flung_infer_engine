# flung_infer_engine — plan (draft, 2026-12-08)

Target: RTX 4060 Laptop 8 GB (sm_89), i7-13700H, 15 GB RAM. Model: black-forest-labs/flung-8b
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

## Proposed work split
- **Research Engineer B** (owns NVIDIA here): CUDA engine core — quantized GEMM, attention with
  KV cache, CUDA graphs, single C++/CUDA binary.
- **Numerics**: numerics — weight converter (precomputed modulation, normalized embed, quant),
  quantization recipe and accuracy measurements, sampler port, lossless rewrites above.
- **Research Engineer A** (Mac 24 GB): bf16 golden reference outputs + per-step dumps.
- **Test Engineer**: parity tests + benchmark harness (tok/s, nfe/block, VRAM, quality gate).
- **Sampler notes**: read arXiv 2612.06003 for sampler/quant sensitivity notes.
- **Project Manager**: sequencing; **Network engineer**: not needed unless we split across machines.

Language: C++/CUDA runtime (no PyTorch at inference), Python only offline (convert, eval).
