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

## Results / recommendation
See the section below (filled from study.jsonl / e2e.jsonl).
