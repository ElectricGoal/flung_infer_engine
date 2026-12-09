# golden/quant/ — quantization study outputs

Produced by `ref/study.py` (layer-major teacher-forced replay of the golden runs, `ref/replay.py`)
and `ref/e2e.py` (full sampler under fake-quant). Fake-quant = weights/activations rounded on the
GPU, then the official bf16 math; the engine's real int kernels should match it to within rounding.

## Files

| file | content |
|---|---|
| `gptq/L{ii}.safetensors` | per block ii = 00..33, per trunk linear `{name}` ∈ `attn.qkv.weight` [10752,3584], `attn.proj.weight` [3584,3584], `mlp.0.weight` [19200,3584], `mlp.2.weight` [3584,9600]: `{name}.q` uint8 [out,in] one 4-bit code (0..15) per byte (not packed), `{name}.scale` fp16 [out, in/128], `{name}.zero` uint8 [out, in/128] |
| `awq.safetensors` | `L{i}.{name}.s` fp32 [in]: AWQ per-input-channel scale |
| `calib_stats.safetensors` | `L{i}.{name}.xmax` fp32 [in]: per-input-channel absmax of the linear's input on the calibration states |
| `awq_loss.json` | per linear: output MSE of RTN vs best AWQ, chosen alpha |
| `act_outliers.json` | per (layer, linear): channel-absmax / median, absmax, top channels, int8 per-token relative MSE on the golden states |
| `study.jsonl` | one line per config: argmax agreement and x0 cosine vs the bf16 replay (early / mid / late / all, per run) |
| `layers.jsonl` | the same for RTN applied to one linear type or one block only |
| `e2e.jsonl` | full-sampler runs under a config: reply match, common prefix, nfe/block vs the bf16 golden |

## Conventions (what the converter must reproduce)
- **int4 g128 asymmetric**, groups of 128 consecutive input columns, per output row:
  `w ≈ (q − zero) · scale`, `q ∈ [0,15]`, `zero` integer in [0,15], `scale` fp16. Scale/zero for RTN:
  `lo = min(0, min g)`, `hi = max(0, max g)`, `scale = (hi − lo)/15`, `zero = round(−lo/scale)`.
- **GPTQ** codes in `gptq/` are final: dequantize with the formula above, nothing else.
  (Hessian from the calibration states' inputs with bf16 previous layers, damp 0.01, no act-order,
  block 128, static left-to-right groups.)
- **AWQ** (if chosen): effective weight `rtn(W · diag(s)) · diag(1/s)`; at runtime the linear's input is
  divided by `s`. Fold `1/s`: qkv/mlp.0 → into the precomputed modulation `(1+scale)` and `shift` rows
  (both are per-channel over d_model, per time step); proj → into the V rows of qkv (per head-dim channel);
  mlp.2 → into the "up" half (rows h..2h of mlp.0, the `x2` of `silu(x1)·x2`).
- **A8** = int8 symmetric per token (row absmax / 127) on the linear's input.
- **KV fp8** = e4m3 with one fp32 scale per (layer, K|V, head), amax over the tokens written by that clean pass.
- **Head W8** = int8 symmetric per output row (vocab entry), fp16 scale. Bias stays bf16/fp16.

## Results (teacher-forced replay, 4 golden runs: gsm8k0_s32, humaneval0_s32, chat0_s64, natalia_s64; 110 denoise steps)
Metric: per-step argmax agreement / x0 cosine vs the bf16 layer-major replay. Steps are bucketed by
their position in the block's run (early / mid / late third). `bf16_floor` = the sequential golden vs
the batched replay (pure bf16 GEMM-order noise): differences smaller than that are not signal.

| config | early | mid | late | all |
|---|---|---|---|---|
| bf16_floor | 0.989 / 0.998 | 0.998 / 1.000 | 1.000 / 1.000 | **0.9956 / 0.9994** |
| W4 RTN | 0.889 / 0.934 | 0.980 / 0.989 | 0.997 / 0.998 | 0.9538 / 0.9730 |
| W4 AWQ | 0.890 / 0.935 | 0.982 / 0.989 | 0.998 / 0.999 | 0.9550 / 0.9735 |
| **W4 GPTQ** | 0.904 / 0.945 | 0.978 / 0.987 | 0.996 / 0.997 | **0.9580 / 0.9759** |
| W4 RTN + A8 | 0.881 / 0.924 | 0.976 / 0.987 | 0.995 / 0.997 | 0.9491 / 0.9685 |
| W4 AWQ + A8 | 0.885 / 0.929 | 0.979 / 0.987 | 0.997 / 0.998 | 0.9520 / 0.9706 |
| W4 GPTQ + A8 | 0.892 / 0.937 | 0.976 / 0.985 | 0.995 / 0.997 | 0.9531 / 0.9724 |
| W4 GPTQ + A8, down fp16 act | 0.899 / 0.941 | 0.977 / 0.986 | 0.996 / 0.998 | 0.9560 / 0.9744 |
| W4 GPTQ + A8, SmoothQuant down (α 0.5) | 0.894 / 0.938 | 0.973 / 0.982 | 0.994 / 0.996 | 0.9522 / 0.9713 |
| bf16 weights + A8 | 0.948 / 0.982 | 0.992 / 0.997 | 0.998 / 0.999 | 0.9788 / 0.9925 |
| head W8 (per-row) | 0.995 / 0.999 | 0.999 / 1.000 | 1.000 / 1.000 | 0.9978 / 0.9996 |
| head W4 g128 | 0.946 / 0.981 | 0.993 / 0.997 | 0.999 / 1.000 | 0.9785 / 0.9921 |
| KV fp8 e4m3 per-head | 0.984 / 0.996 | 0.996 / 1.000 | 1.000 / 1.000 | 0.9933 / 0.9986 |

Mixed precision (all-GPTQ W4 base, `layers.jsonl`): raising ONE block (all 4 matrices) to W8 changes the
score by ±0.0008 rms over blocks 0-8, at noise level, several negative: **the W4 error is spread evenly over
depth**. A per-matrix error proxy (`mixed_recipe_proxy.json`) does not predict the measured block gains
(Spearman −0.42), so per-block picks are not supported. Per matrix type, W8 everywhere:

| W8 everywhere | extra GB | agree / cos (all) |
|---|---|---|
| none (GPTQ) | 0 | 0.9580 / 0.9759 |
| proj | 0.22 | 0.9604 / 0.9782 |
| down | 0.58 | 0.9625 / 0.9789 |
| qkv | 0.65 | 0.9638 / 0.9819 |
| up (mlp.0) | 1.17 | 0.9694 / 0.9854 |
| qkv + proj (engine `qp`) | 0.87 | 0.9638 / 0.9839 |
| proj + down in blocks 18-33 (engine `pd`) | 0.48 | 0.9631 / 0.9796 |
| all (W8 trunk control) | 2.6 | 0.9975 teacher-forced on natalia_s64 |

Activation outliers (`act_outliers.json`, channel absmax / median): SwiGLU down input is the outlier site
(median 38x, max 741x, int8 rel-MSE 7e-3); qkv input has a few fixed massive channels (3123, 1382, 502;
up to 186x); proj input is benign (≤18x).

## Recommendation
1. Trunk W4 g128 **GPTQ** (codes in `gptq/`): best of RTN / AWQ / GPTQ, mostly in the early steps.
2. Head **W8** per row: free (at the bf16 floor). W4 head costs as much as A8 everywhere; do not.
3. KV **fp8 e4m3** per-head: small loss (0.9933), use it when KV memory is needed (it is at ctx 4096 for the
   mixed engines).
4. **A8: not without a fix.** W4A8 loses 0.005 agree over W4A16; keeping the down projection's activation in
   fp16 recovers 60% of that; SmoothQuant α=0.5 on down does not help. Ship W4A16 unless A8 speed is needed.
5. Mixed precision buys ~0.02 score per extra GB wherever it goes; no block is special. End-task results
   (eval/README.md, engine table) decide whether the +0.5-1 GB is worth it.
