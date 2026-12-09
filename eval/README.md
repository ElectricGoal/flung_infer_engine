# eval/ — FLUNG 8B accuracy / speed harness

`python eval/run_eval.py --backend {ref|cmd} --task {gsm8k|humaneval} [--steps 32] [--seeds 1973,1974,1975]`

- **gsm8k**: first 200 of `openai/gsm8k` main/test; prompt = question + "Please reason step by step,
  and put your final answer within \boxed{}."; score = last `\boxed{}` number (else last number) == gold
  after `####` (numeric compare).
- **humaneval**: fixed subset = every 4th problem of `openai/openai_humaneval` (HumanEval/0, /4, …, 41
  problems); prompt asks for the full function in a ```python block; pass@1 by running
  `code + test + check(entry_point)` in a sandbox: `python -I`, empty env, temp cwd, rlimits
  (2 GB AS, 10 s CPU, 1 MB files, 64 procs), own session, no network namespace via `unshare -rn`
  when available, 10 s wall timeout.
- 3 seeds, defaults stable_stop 4, temperature 0.3, top_p 0.9, max_new_tokens 1024.
- Output: `eval/results/<tag>.jsonl` (per sample) and a row in `eval/results/summary.jsonl`:
  `acc_per_seed`, `acc_mean`, `acc_sd`, `bar`, `nfe_per_block`, `tok_per_s` (reply tokens / generation
  wall time, prefill included), `peak_vram_gib`.

Bars (lab bf16, mean of 3 seeds): 64+ES GSM8K 87.9, HE 70.7; 32+ES GSM8K 88.5, HE 70.3.
Our HE number is on a 41-problem subset and our prompt format may differ from the lab's: compare
engine vs our own bf16 numbers first, the lab bar second. A 41-problem subset has ±7 pt sampling
noise per seed, GSM8K-200 about ±2.3 pt — gate on ≥ 3 seeds.

## Backends
- `ref`: the streamed bf16 reference in-process (`--quant '<spec json>'` applies a fake-quant config from
  `ref/configs.py`). ~1–2 s per forward: a GSM8K item is ~3 blocks × ~25 forwards ≈ 2 min, so only spot checks.
- `cmd`: the engine as a long-running process. **Contract**: started once with `--cmd "<argv>"`; reads one
  JSON request per stdin line, writes exactly one JSON response line per request to stdout (logs to stderr).

Request:
```json
{"id": "gsm8k/0@1973", "messages": [{"role": "user", "content": "..."}], "steps": 32, "stable_stop": 4,
 "seed": 1973, "max_new_tokens": 1024, "temperature": 0.3, "top_p": 0.9}
```
The engine renders `messages` with the official chat template (Qwen3 template, then delete
`"<think>\n\n</think>\n\n"`, see `generation_flung.render`).

Response:
```json
{"id": "gsm8k/0@1973", "text": "...", "n_tokens": 143, "nfe_per_block": 21.5, "seconds": 3.2}
```
`text` = decoded reply up to `<|im_end|>` with special tokens skipped, stripped; `nfe_per_block` = denoise
forwards / reply blocks (not counting clean passes), as `generation_flung.generate`. `seconds` optional.
Peak VRAM is measured by the harness from `nvidia-smi` for the engine's PID.

## Engine results (frozen binary sha256 d875be46…, GSM8K-200 and HumanEval-164, seeds 1973/1974/1975)
Accuracy is the 3-seed mean (per seed in brackets). Paired = per-problem difference vs gptq s64 (same steps, same task):
bootstrap 95% CI and sign test p. fwd/blk = mean forward passes per 128-token block. Peak VRAM in MB.
On main builds (from 295307d) W4A8 is the default: the plain gptq rows here were W4A16 and need `--no-a8` to reproduce; `--a8` is a no-op.
Reproduce: `python eval/compare.py --task gsm8k|humaneval [--steps 32] gptq <tag>`.

| config | GSM8K | HumanEval | paired HE vs gptq | fwd/blk GSM8K / HE | tok/s GSM8K / HE | peak |
|---|---|---|---|---|---|---|
| gptq s64 | 89.50 (89.5/89.5/89.5) | 68.09 (68.9/66.46/68.9) | — | 21.6 / 16.95 | 73.1 / 104.1 | 6976 |
| gptq_ss6 (stable-stop 6) | 89.50 (90.0/89.0/89.5) | 68.29 (71.34/66.46/67.07) | +0.20 [−1.63, 2.03] p=1.0 | 26.14 / 19.99 | 63.1 / 84.5 | 6976 |
| gptq --a8 | 88.67 (89.0/87.0/90.0) | 69.51 (68.9/68.9/70.73) | +1.42 [−0.81, 3.86] p=0.66 | 22.6 / 17.43 | 103.7 / 147.8 | 6978 |
| gptq s32 | 89.50 (89.5/90.0/89.0) | 66.66 (64.63/67.68/67.68) | not paired (different steps) | 17.23 / 13.13 | 88.4 / 123.4 | 6930 |
| qp_kvfp8 (W8 qkv+proj) | 89.83 (88.0/91.0/90.5) | 66.87 (68.29/67.07/65.24) | −1.22 [−4.67, 2.24] p=0.86 | 21.72 / 17.42 | 74.3 / 99.6 | 6807 |
| pd_kvfp8 (W8 proj + down 18-33) | 89.67 (87.5/90.5/91.0) | 68.09 (68.9/65.85/69.51) | 0.00 [−2.64, 2.64] p=1.0 | 21.44 / 17.13 | 77.4 / 100.7 | 6427 |
| w8_ceiling (W8 trunk, kv-fp8, ctx 1024) | not run | 68.90 (69.51/67.68/69.51) | +0.81 [−3.05, 4.88] p=0.73 | — / 15.63 | — / 106.9 | 7803 |
| lab bar 64+ES / 32+ES | 87.9 / 88.5 | 70.7 / 70.3 | | | | |

GSM8K paired vs gptq: ss6 0.0 [−0.5, 0.5], a8 −0.83 [−2.17, 0.5] p=0.42, qp +0.33 p=0.79, pd +0.17 p=0.79.
No config differs from gptq beyond the seed spread on either task. All GSM8K results beat the lab bars.
HumanEval sits 1-3 pts under the lab bar for every config, the W8 trunk included, so that gap is harness,
prompt or sampler, not W4 quantization; no reply hit max-new and no failure is an extraction failure
(`eval/failures.py`). Mixed-precision recipes (`golden/quant/recipe_qp.json`, `recipe_pd.json`) buy nothing
measurable on end tasks.
