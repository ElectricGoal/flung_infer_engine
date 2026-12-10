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
| original bf16 (`ref` backend, current extraction) | not run | 66.67 (65.24/66.46/68.29) | not paired vs gptq; vs a8 see below | — | — | — |
| lab bar 64+ES / 32+ES | 87.9 / 88.5 | 70.7 / 70.3 | | | | |

GSM8K paired vs gptq: ss6 0.0 [−0.5, 0.5], a8 −0.83 [−2.17, 0.5] p=0.42, qp +0.33 p=0.79, pd +0.17 p=0.79.
No config differs from gptq beyond the seed spread on either task. All GSM8K results beat the lab bars.
HumanEval sits 1-4 pts under the lab bar for every config, the W8 trunk and the original bf16 model included, so
W4 quantization does not explain that gap (harness, prompt or sampling are the likely causes); no reply hit max-new. 1-3 failures per 492 were extraction failures
(see "HumanEval gap to the lab bar" below; the table's flags use the pre-fix extraction). Mixed-precision recipes (`golden/quant/recipe_qp.json`, `recipe_pd.json`) buy nothing
measurable on end tasks.

## HumanEval gap to the lab bar (2026-12-09)
Engine: main build sha256 d3ec2133… (`eval/bin/flung_engine.d3ec2133`), `out/flung8b_gptq.eng`, W4A8 default,
HE-164 × seeds 1973-1975, s64, ES 4. Its replies are byte-identical to the `gptq --a8` row (492/492), so that row is
the baseline. Runs: `eval/gap_queue.sh`; failure audit and extraction-only re-scoring: `python eval/he_audit.py <jsonl>`
(output in `results/he_audit.txt`).

**What the lab states** (model card README, generation_config.json, generation_flung.py, paper arXiv 2612.06003):
- Dataset: "HE" and "HE+" reported as separate columns (card table, paper Table 2), so HE is plain HumanEval. Problem count: not stated.
- Prompt format, system prompt, instruction wording: not stated. Chat use goes through `render()` (Qwen3 template, empty
  think block removed; generation_flung.py). Paper Table 2: "zero-shot open-ended generative benchmarks".
- Max new tokens: not stated for the eval. Default `max_new_tokens: 2048` (generation_config.json).
- Stop rule: "Decoding stops after the block that contains <|im_end|>" (generation_flung.py docstring).
- Sampler: "temperature 0.3, top-p 0.9" for all rows (card); 64 steps + ES n=4 / 32 + ES; SDE γ=5, linear grid,
  ω=1 for the distilled model (paper App. D, Table 6).
- Code extraction: not stated. Test timeout or sandbox: not stated.
- pass@1 method / samples: "mean of 3 seeds" (card), one sample per problem per seed implied but not stated. Seeds: not stated.

**Our harness vs that**: same render, same sampler settings, same stop rule, ES 4, 3 seeds. Differences: our
instruction prompt (theirs not stated); max_new 1024 vs default 2048 (no reply exceeded 504 tokens, and the budget
only shortens a block that reaches it, so outputs are identical); extraction (theirs not stated).
Engine sampler vs `generation_flung.py` (`sample_block`, `top_p_mask`, `generate`) checked by reading `src/engine.cu`
`sample_block`/`generate` and `src/sampler.cu`: same backtrack/arrival order, the RNG draw before an early stop, the ES
counter, the exclusive-mass top-p keep rule, prompt padding to the block grid. No difference found. The RNG stream
(Philox vs torch) differs by design.

**Failure audit, gptq a8 (= main build), 150 failures of 492**: 133 wrong logic (assert), 5 unpaired code fence
(HumanEval/64 ×3 open the reply without the opening fence and are also wrong logic; /156@1974 closes with `()`
and passes once the fence is handled; /5@1973 is garbled), 3 syntax errors from garbled tokens (`{...]`,
`range(1 1)`, a lost indent), 3 TypeError, 2 IndexError, 2 ValueError, 2 SyntaxError raised by `eval` inside
/160 (logic). 0 missing-import or missing-helper failures, 0 extra text inside the code block, 0 harness errors.
W8 (153 failures): 131 assert, 6 NameError from incoherent variable names (`lambda x: (t[0], …)`,
`[n for num in x …]`), 5 unpaired fence, 3 syntax, 5 IndexError, 3 ValueError. Roughly 5 (a8) to 12 (W8)
failures per 492 are token-level incoherence (parallel decoding), not harness.

| candidate cause | change (one per row) | HE mean | paired vs unchanged, pts [95% CI], sign p |
|---|---|---|---|
| unchanged | our prompt, legacy extraction | 69.51 | — |
| extraction: stray fence | drop an unpaired fence line (now `tasks.extract_code`) | 69.72 | +0.20 [0, 0.61] p=1.0 (1 reply) |
| extraction: helpers/imports | full prompt before the code | 69.51 | 0.00 (0 replies) |
| extraction: multi-block | join all fenced blocks | 69.51 | 0.00 (no multi-block replies) |
| prompt: bare stub | user message = HumanEval prompt only | 58.94 | −10.57 [−15.65, −5.49] p<0.001 |
| prompt: bare stub, fixed extraction | as above, re-indent stripped body + fence fix | 67.07 | +8.13 vs bare-stub legacy; still −2.65 vs our fixed 69.72 |
| prompt: EvalPlus instruction | EvalPlus chat instruction, no response prefix | 65.85 | −3.66 [−6.91, −0.61] p=0.10 (66.67 fixed) |
| max_new 2048 | not run: identical outputs by construction | 69.51 | 0 |
| sampler difference | none found in code | — | — |
Same extraction fix on saved rows: W8 68.90 → 69.11, gptq W4A16 68.09 → 68.70.

**Conclusion: partly explained, not closed.** Extraction accounts for 0.2 pt (a8, W8) to 0.6 pt (W4A16). No tested
prompt beats ours. The remaining gap is 1.0 pt (a8: 69.72 vs 70.7) and 1.6 pt (W8: 69.11). Seed-to-seed SD of one
run is 1.1-1.4 pt here, so the 3-seed mean has SE ≈ 0.7 and a difference of two 3-seed means has SE ≈ 1.0: the a8 gap
is within seed noise (one of our seeds, 70.73, is above the bar), and the W8 gap is about 1.6 SE. Not measured: the lab's
exact prompt and extraction (not published).

**Our own bf16 reference (2026-12-10)**: HE-164 × 3 seeds gives 66.67 with the current extraction, against 69.72 for a8:
+3.05 [−0.61, 6.91] p=0.44 for the engine. bf16 is 4 pt under the bar in this harness, so the gap is not quantization.
Garbled-token failures: 12 for bf16, 6 (plus 3 unclear) for a8, so no sign that the engine has more of them.
Details: [RESULTS.md](../RESULTS.md#humaneval-engine-vs-the-original-bf16-model); replies: `results/ref_bf16_humaneval_s64.jsonl`.
