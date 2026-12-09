# golden/ — bf16 reference dumps for FLUNG 8B

Produced by `ref/golden.py` on the laptop with the **official** `modeling_flung.py` /
`generation_flung.py` (imported unchanged; blocks streamed through the GPU one at a time by
`ref/stream_model.py`), CUDA bf16 autocast exactly as `_autocast`. Seed 1973, stable_stop 4,
temperature 0.3, top_p 0.9, max_new_tokens 1024.

All tensors are `.safetensors`; metadata is `manifest.json`. Load in C++ with any safetensors
reader (8-byte LE header length + JSON header + raw little-endian data).

## Runs

`golden/<prompt>_s<steps>/` for prompt in {`gsm8k0`, `humaneval0`, `chat0`} (texts in
`ref/prompts.py`; the exact rendered `prompt_ids` are in the manifest — use those, do not
re-tokenize) and steps in {32, 64}.

### manifest.json
| key | meaning |
|---|---|
| `messages`, `prompt_ids`, `pad` | chat messages, rendered prompt ids, `pad = (-len) % 128` (prompt positions start at `pad`) |
| `settings` | steps, stable_stop, seed, temperature, top_p, max_new_tokens |
| `noise[k]` | draw k: `{block, step, kind, shape}`; kind ∈ `init` (x at block start, step −1), `backtrack` (z of the SDE backtrack of `step`), `arrival` (z of the arrival re-noise after `step`) |
| `steps[j]` | global denoise step j: `{block, step, sigma, t_next, positions:[p0,p1), argmax}` — `sigma` is the backtracked level **s** fed to the model, `t_next` is `t_ref`; `argmax` is omitted here (tensor below) |
| `blocks[b]` | `{ids: committed argmax ids (128), nfe: denoise forwards used}` |
| `nfe_per_block`, `reply_ids`, `text` | official `generate` outputs |
| `hidden_clean_positions` | positions of the clean pass dumped in `hidden_clean_lastprefill` |
| `timing` | wall seconds, forwards, median s/forward of the streamed reference |

### noise.safetensors
`z00000 … zNNNNN`: fp32 `[L, 3584]` in draw order (index = position in `manifest.noise`).
Replaying these instead of the RNG reproduces the reference trajectory.
Order per block: `init`, then per step `backtrack`, `arrival` (the arrival draw also happens on
the step that triggers the early stop; the last step of a block that runs all `steps` has no arrival).

### steps.safetensors (j = global step index, 4 digits)
| tensor | dtype / shape | meaning |
|---|---|---|
| `s{j}.x_in` | fp32 [L,3584] | model input x after the SDE backtrack |
| `s{j}.argmax` | int32 [L] | argmax of the step's logits (= readout) |
| `s{j}.top5_val`, `s{j}.top5_idx` | fp32 / int32 [L,5] | top-5 logits per token |
| `s{j}.x0` | fp32 [L,3584] | clean estimate E[normalize(E)·1.2] under softmax(top_p(logits/0.3), 0.9); absent on a block's final step when it ran all `steps` (the sampler returns before computing it) |

Self-cond hint (not stored, exactly derivable): `hint(step 0) = 0`, `hint(step k) = x0(step k−1)` of the same block.
Next x: `x_after_step_k = (1 − t_next)·x0_k + t_next·z_arrival_k`; `x_in(k+1) = a·x_after_k + sqrt(s² − (a·t)²)·z_backtrack_{k+1}`.

### hidden_*.safetensors (per-layer, fp32)
- `hidden_denoise_b0s0`: first denoise step of reply block 0 (input `s0000.x_in`, hint 0).
- `hidden_clean_lastprefill`: the last prefill chunk (sigma 0, clean input = hint = normalize(E[id])·1.2), with all earlier prompt chunks already cached.

Keys: `h_in` = `self_cond_proj([x, hint])` (trunk input, bf16 values upcast), `h_00`…`h_33` = output of
block i (residual stream, bf16 values upcast), `h_normout` = after the final no-affine LayerNorm.
Shapes `[L, 3584]`. These are identical between `_s32` and `_s64` only for the clean dump.

## Tolerances to expect
The reference itself runs bf16 with cuBLAS; a correct fp16/bf16 engine should match `argmax`
on ≥ 99% of tokens per step and x0 cosine ≥ 0.999 on fixed inputs; quantized engines: see `quant/README.md`.
