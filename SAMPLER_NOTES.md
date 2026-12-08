# FLUNG 8B: sampler and numerics notes for the engine (2026-12-08)

Sources: `models/flung-8b/generation_flung.py`, `modeling_flung.py`, `config.json`, the HF card, and arXiv 2612.06003 (sections after ~40k chars read only as a summary).
These notes add to `PLAN.md`. Each item says whether it is exact or a judgment call.

## A. Facts from the reference code that the engine must reproduce

1. **The Euler / flow-map branch never runs with the shipped sampler (exact).** `ts = linspace(1, 0.01, steps+1)`, so `t_next >= 0.01 > EPS_MIN = 0.001` on every step. Every step therefore takes the "arrival" path `x = (1-t_next)*x0 + t_next*z`.
   - `r` (`flow_velocity_head`) is never used. Do not compute it.
   - `t_ref` still matters: `c = time_embed(s) + ref_time_embed(t_next)` whenever sigma != 0. Fold it into the precomputed modulation table.
   - PLAN.md's "flow-map Euler jump" wording should say "arrival re-noise".
2. **Per-step schedule (exact, deterministic).**
   - `a = clip(1 - 5*(t - t_next), 0, 1)`; for 64 steps, `a = 1 - 5*0.99/64 ≈ 0.9227` (constant).
   - `s = 1 - a(1-t)`, `x <- a*x + sqrt(s^2 - (a t)^2) * z`.
   - The model sees sigma = **s**, not t.
   - So each step uses one (s, t_next) pair, which means one modulation row per (steps, i). Build tables for 32 and 64 steps, plus one sigma=0 row for clean passes, which gets no `ref_time_embed`.
3. **Two fresh noise draws per step** (backtrack z, arrival z), plus the initial `x ~ N(0,I)` in fp32, all `[128, 3584]`. The arrival draw happens even on the step that stops early.
   - Bit-exact torch RNG parity is not needed. Use curand Philox with a seed and check parity statistically (section C).
4. **Attention is bidirectional inside a block, block-causal across blocks.** This holds for prefill too.
   - The prompt is chunked on the 128 grid, offset by `pad = (-len) % 128`. The first chunk is short and starts at position `pad`.
   - Prompt positions start at `pad`, not 0, so the reply starts on a block boundary.
   - Do not use a token-causal mask anywhere.
5. **Clean passes.** Inputs are `normalize(E[id]) * 1.2`, sigma = 0, and self_cond = the same clean vector.
   - After each committed block there is one extra 128-token forward to write its K/V. That is about 27.7 forwards per block at defaults, not 26.7.
6. **Readout.** Committed tokens are the plain `argmax(logits)` of the last step run.
   - Temperature 0.3 and top_p 0.9 only shape the self-cond hint and the next x, through `x0 = softmax(top_p(logits/0.3)) @ (normalize(E)*1.2)`.
   - Early stop happens when the argmax of the **whole** block is unchanged for 4 consecutive steps.
7. **Precision in the reference.** It runs under CUDA bf16 autocast, with sampler state `x`, noise and time in fp32, and RoPE/norms upcast to fp32. Keep x, x0 and the noise in fp32 in the engine.

## B. Speed levers, ranked by (speed gain) / (quality risk)

1. **Default to `steps=32` with early stop.** This comes from the lab's own table and needs no engine work.
   - 32+ES: 6.5 tok/fwd, GSM8K 88.5, HE 70.3, IFEval 75.6, MT-Bench 5.71.
   - 64+ES (shipped default): 4.8 tok/fwd, GSM8K 87.9, HE 70.7, IFEval 76.0, MT-Bench 5.68.
   - Quality is within the 3-seed noise, for about 1.35x fewer forwards. Expose `--steps 64` for parity runs.
2. **W4A8 (int4 weights, int8 activations on IMMA tensor cores).** At M=128 per forward the trunk is compute-bound (PLAN.md cost model).
   - On Ada GeForce, int8 / fp8 tensor throughput is about 2x fp16-with-fp32-accumulate. W4A16 saves memory but not time.
   - W8A8 gives the same speed but its trunk is about 5.3 GB, which does not fit next to the head, embedding and KV.
   - W4A8 (QServe-style: int4 dequantized to int8 in registers) gets both the 2.9 GB footprint and int8 speed. Rough estimate: about 115 ms per fp16 forward vs about 60 ms per int8 forward. Measure this.
   - Activation outliers: QK-norm and the no-affine LN plus adaLN make the attention inputs well-scaled. The SwiGLU down_proj input is the usual outlier spot. Keep a per-token act scale and consider fp16 (or SmoothQuant-scaled) down_proj if parity fails there.
3. **Sparse clean estimate needs a dense fallback (correction to PLAN.md "lossless win 2").**
   - Near t≈1 the input is pure noise. The predicted distribution is close to a marginal, and even at T=0.3 the 0.9 nucleus can hold hundreds to thousands of tokens.
   - Late steps are nearly one-hot. Use top-k (k≈256) with a per-row mass check, and fall back to the dense `[128x152k]x[152k x3584]` GEMM (~70 GFLOP, a few ms) for rows whose nucleus does not close.
   - Log the nucleus size per step on real prompts before tuning k.
4. **Skip `flow_velocity_head`** (A.1). This is small, but it is free.
5. **Truncate work after `<|im_end|>`.** No: positions inside a block must stay 128 to match the reference. Just stop after that block, as the reference does.

## C. Quality metrics specific to a flow sampler

Logit cosine alone is not enough. Track these against the bf16 reference:
1. **Per-step parity on fixed inputs.** Feed the same (x_s, s, t_ref, hint, cache) to both. Compare the argmax agreement of logits and the cosine of x0. Do this at early, middle and late steps, because errors at large t are the least damaging (they get re-noised).
2. **NFE per block.** Quantization noise makes argmax flicker, which delays the 4-step-stable stop. A quantized model can lose speed this way even when accuracy holds.
   - Gate: mean nfe/block within +5% of bf16 at the same steps.
3. **End-task accuracy.** Use GSM8K-200 and HumanEval-164 with 3 seeds each. Seed noise is large because sampling is stochastic: the lab averages 3 seeds and the 32 vs 64 differences are within ±1 pt.
   - Compare against the bf16 mean, not one run.
4. **Distribution check instead of RNG parity.** For one prompt, run N=20 seeds in both the engine and the reference and compare first-block token-match rates. Exact output equality is not expected.

## D. Memory note
- KV cost is 487 KB/token in fp16 (56 KV heads, no GQA), so it dominates beyond about 2k context. FP8 e4m3 KV with a per-head scale is the cheap fix.
- K goes through RMSNorm (QK-norm) before RoPE, so K values are bounded and suit FP8 well.

## Open / not checked
- I have not read the paper's later sections verbatim (distillation details, any quantization study).
- I have not checked whether the community GGUF quants on HF implement this sampler. llama.cpp has no flow-LM sampler I know of, so treat them as unverified.
