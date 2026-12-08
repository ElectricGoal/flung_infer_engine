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
