# flung_infer_engine

A small C++/CUDA inference engine for diffusion language models on a laptop with an NVIDIA RTX 4060 (8 GB VRAM) and 16 GB of RAM. There is no PyTorch at inference; Python is only used for the offline converter and the tokenizer front end. Two models run on it:

| Model | Kind | Original | Engine file | Speed on the RTX 4060 |
|---|---|---|---|---|
| [FLUNG 8B](https://huggingface.co/black-forest-labs/flung-8b) | semi-autoregressive flow model, 128-token blocks | 18 GB bf16 | 4.46 GB | 167 to 232 tok/s |
| [ZAYA1.5-8B-Diffusion](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) | self-speculative diffusion model: drafts with a diffusion head, verifies autoregressively in the same pass | 19 GB bf16 | 6.00 GB | 87 to 153 tok/s (86 on short replies without the drafts) |

Most of this README is about FLUNG 8B, the first model. ZAYA has [its own section](#zaya15-8b-diffusion).

Project site (visual explainer): <https://electricgoal.github.io/flung_infer_engine/>

Ready-to-use engine files (no conversion needed): <https://huggingface.co/ElectricGoal/flung-8b-engine>, see [Quick start](#quick-start).

## Headline numbers

NVIDIA RTX 4060 (8 GB VRAM), 16 GB RAM, 64 steps, default engine file (Orbit: 4-bit weights and activations, no calibration data). Scores: 8 seeds; speeds: 3 seeds. Full tables are in [RESULTS.md](RESULTS.md) and [eval/README.md](eval/README.md).

| | Engine | Original bf16, run by me | Original bf16, lab's number |
|---|---|---|---|
| GSM8K (200 problems) | 88.0 | not run | 87.9 |
| HumanEval (164 problems) | 68.5 | 68.9 | 70.7 |
| Speed, GSM8K / HumanEval prompts | 167 / 232 tok/s | n/a | n/a |
| Peak VRAM during eval | 6821 MB | does not fit in 8 GB | n/a |
| Context | ~5.1k tokens (fp16 KV), ~10.2k (`--kv-fp8`) | n/a | n/a |
| Reliable recall of a fact | up to ~3k tokens before the question | up to ~3k tokens | n/a |

The context figures are interpolated under a 7.3 GB budget, which leaves room for other programs. The default `--ctx 4096` takes 6.8 GB; `--kv-fp8` brings it to 5.8 GB. Longer prompts fit, but the model does not use all of the text. It reliably finds a fact up to ~3k tokens before the question. At ~3.5k tokens back it finds 13 of 20, at ~3.9k back 8, and from ~4.4k back none; a fact near the end is always found, also in an 8k prompt. Where I ran the original bf16 model on the same prompts, the engine is level with it (13 against 9 at ~3.5k back), so this looks like a limit of the model, not of the compression. The GPTQ and SVDQ weights lose the fact earlier, from ~2.5k back (details in [RESULTS.md](RESULTS.md#recall-in-long-prompts)). tok/s varies a lot per prompt; see [RESULTS.md](RESULTS.md).

I also ran the original bf16 model through my own HumanEval setup (same prompts, scorer and 3 seeds). It scores 68.9 on an NVIDIA L4. On the same seeds the engine scores 68.1 (-0.8 points, 95% CI -4.7 to +3.3), so there is no measurable loss ([details](RESULTS.md#humaneval-engine-vs-the-original-bf16-model)).

### Compared with llama.cpp

The same model also exists as [GGUF files for llama.cpp](https://huggingface.co/therealluro/Luro-FLUNG-8B-Heretic-GGUF) (an abliterated edit of FLUNG 8B). Same RTX 4060, same exams, seeds and sampler settings, all layers on the GPU:

| | Orbit, this engine | IQ4_XS | Q4_K_M | Q3_K_M |
|---|---|---|---|---|
| File | 4.46 GB | 5.10 GB | 5.86 GB | 4.79 GB |
| HumanEval (164 problems, 3 seeds) | 68.1 | 66.3 | 65.9 | 61.2 |
| GSM8K (200 problems, 3 seeds) | 88.0 | 90.0 | 89.0 | 89.3 |
| Seconds per reply, HumanEval / GSM8K | 0.96 / 0.93 | 2.99 / 2.84 | 2.97 / 3.11 | 3.09 / 3.42 |
| Time per denoise forward | 23.6 ms | 69.1 ms | 74.8 ms | 74.7 ms |
| Peak VRAM | 6821 MB | 6722 MB | 7436 MB | 6484 MB |

A reply takes about a third of the time. Both runners need the same number of forwards per block, so the gain is all in the time of one forward. The scores are level, except Q3_K_M on HumanEval (-6.9 points, 95% CI -12.2 to -1.6). The weights are not identical (that model carries an abliteration edit), so read the scores as a check that speed was not bought with accuracy. Details and limits: [RESULTS.md](RESULTS.md#compared-with-gguf-files-in-llamacpp).

## ZAYA1.5-8B-Diffusion

[ZAYA1.5-8B-Diffusion](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) (Zyphra, Apache 2.0) is a different kind of diffusion language model. It is a 40-layer mixture-of-experts model (16 experts per layer, one per token) with a diffusion draft head. In one forward pass it checks the tokens drafted in the pass before, exactly as an autoregressive model would, and drafts the next ones. The output is the same as plain autoregressive decoding; the drafts only make it faster.

The engine runs it on the RTX 4060 from a 6.00 GB file (`zaya_engine`, `src/zaya*`). The experts, which hold 8 of the 8.8 billion parameters, are quantized with Orbit (4-bit weights and activations, no calibration data), as for FLUNG.

| RTX 4060 (8 GB VRAM), default engine file | |
|---|---|
| Speed with drafts, greedy | 153 tok/s (4.4 tokens per forward, 28.7 ms per forward) |
| Speed with drafts, temperature 0.6 / top-p 0.95 | 149 tok/s (4.5 tokens per forward) |
| Speed without drafts (`--ar`) | 86 tok/s (11.6 ms per forward) |
| Output with drafts against without, greedy | identical, 20 of 20 replies |
| Same next token as the original bf16 model | about 91% of positions (1,374 positions of exam answers) |
| Speed over whole exams, where replies are long | 87 tok/s on GSM8K, 99 tok/s on HumanEval (3.2 and 3.7 tokens per forward) |
| GSM8K, first 200, greedy | 86.5% (173); 31 replies hit the 4096-token limit, and 166 of the 169 that finished are right |
| HumanEval, 164, greedy | 75.6% (124); 17 replies hit the limit |
| HumanEval, 164, temperature 0.6 / top-p 0.95 | 77.4% (127); 19 replies hit the limit |
| VRAM | 6406 MiB at the default `--ctx 4096`; 6890 MiB with a 12k-token prompt at `--ctx 16384` |
| Converting | 5.5 min on the CPU, 6.3 GB of RAM |

The first three speeds are decode speeds on 20 exam prompts with 256 new tokens, two alternating rounds. In long replies fewer drafts are accepted and attention over the longer text takes more time, so whole exams run at 87 to 99 tok/s. I could not run the original bf16 model's exams on this laptop (19 GB), so there is no bf16 score to compare with; the lab publishes neither exam.

**Replies are long.** With thinking off the model still reasons at length in its reply: the median GSM8K reply is 949 tokens, and 31 of 200 reach the 4096-token limit, most of them without an answer. I checked that this is not a repetition loop or a wrong chat template, and the bf16 model agrees with the engine's next token along such replies as often as elsewhere, but I have no bf16 replies to compare lengths with. A GSM8K reply that finishes is almost always right. Read the GSM8K score with that in mind.

```sh
cmake -S . -B build -G Ninja && ninja -C build zaya_engine

# Option A: download the engine file and tokenizer (6 GB)
hf download ElectricGoal/zaya1.5-8b-diffusion-engine zaya8b_orbit.eng --local-dir out
hf download ElectricGoal/zaya1.5-8b-diffusion-engine tokenizer.json tokenizer_config.json chat_template.jinja --local-dir models/zaya

# Option B: convert the original model yourself (19 GB download, 5.5 min, CPU only)
hf download Zyphra/ZAYA1.5-8B-Diffusion --local-dir models/zaya
python tools/convert_zaya.py models/zaya out/zaya8b_orbit.eng

tools/zaya "What is 17 * 23?"                                  # greedy, with drafts
tools/zaya "..." --temperature 0.6 --top-p 0.95 --seed 1       # the lab's sampling setting
tools/zaya "..." --think on --max-new 4096                     # with a thinking block; --ar turns the drafts off
```

`tools/zaya` needs `transformers` for the tokenizer and chat template. The raw engine reads token ids and prints JSON, like `flung_engine`: `build/zaya_engine out/zaya8b_orbit.eng [--ar] [--drafts 7] [--temperature T --top-p P --seed N] [--max-new N] [--ctx N] < ids.txt`.

How it is built:

- **Experts: Orbit W4A4.** One fixed rotation is shared by all experts, so a token's activations are rotated and quantized once per layer. Every input is close to Gaussian after one rotation, so no second rotation is needed here.
- **Attention: 8-bit weights, fp16 activations.** Attention is small (about 2% of the weights) but the most sensitive part: at 4 bits it causes two thirds of the total loss.
- **Output head and embedding: int8. Draft head: Orbit W4A4 plus an int8 Markov table.** Quantizing the draft head can change which drafts are proposed, never the output.
- **Sampling with drafts** uses block verification, so the sampled text has the same distribution as without drafts. I checked this over 1,500 seeds.
- Router, convolutions and norms stay fp32.

Not done: a bf16 exam baseline, context beyond 12k tokens (decode falls to 43 tok/s at 12k), other GPUs. The quantization study, every check and the exam details are in [eval/zaya/study.md](eval/zaya/study.md); numbers are in [RESULTS.md](RESULTS.md#zaya15-8b-diffusion).

## Requirements

- NVIDIA GPU with sm_89 (main machine: NVIDIA RTX 4060 with 8 GB VRAM, 16 GB RAM, nvcc 13.5; also run on an NVIDIA L4 with CUDA 13.0), CMake, Ninja.
- Python with `torch`, `numpy`, `safetensors`, `tokenizers` and `jinja2` for the converter and `tools/flung`. Versions I used are pinned under [Pinned versions](#pinned-versions).
- Disk: 4.5 GB for the engine file, plus 18 GB for the original bf16 model if you convert it yourself (Option B).
- RAM: converting (Option B) peaks at about 7.2 GB, so 16 GB is enough.

## Quick start

Three steps: build the engine, get an engine file, run it.

### Step 1. Build the engine

```sh
cmake -S . -B build -G Ninja && ninja -C build
```

### Step 2. Get the engine file

You need `out/flung8b.eng` (the quantized model) and the tokenizer in `models/flung-8b/`. Pick **one** option.

**Option A: download it (recommended, about 4.5 GB, no conversion)**

```sh
hf download ElectricGoal/flung-8b-engine flung8b_orbit.eng --local-dir out
mv out/flung8b_orbit.eng out/flung8b.eng
hf download ElectricGoal/flung-8b-engine tokenizer.json tokenizer_config.json --local-dir models/flung-8b
```

**Option B: convert it yourself from the original model (18 GB download, then 1-3 min)**

```sh
# download the original bf16 model (CC BY-NC 4.0) into models/flung-8b
hf download black-forest-labs/flung-8b --local-dir models/flung-8b

# convert it to the engine file, then check the result
python tools/convert.py models/flung-8b out/flung8b.eng --orbit 4 --orbit-twice mlp.2
python tools/check_convert.py models/flung-8b out/flung8b.eng
```

Orbit needs no calibration data, so nothing else has to be downloaded. The converter rebuilds the engine file of Option A up to floating-point rounding: a few hundred of its 5.2 billion 4-bit codes and the last digit of some scales and table entries can differ with your CPU or GPU, so the checksum may not match and replies can be worded differently. Without `--orbit`, `--svdq` or `--gptq` it uses plain round-to-nearest W4, which is lower quality (see [RESULTS.md](RESULTS.md)).

Three other weight versions are available, see [Weight versions](#weight-versions).

### Step 3. Run

```sh
python tools/flung "What is the capital of France?"
python tools/flung "..." --kv-fp8                 # 1 GB less VRAM: use it if other programs need the GPU
python tools/flung "..." --steps 32               # faster
```

`tools/flung` prints the reply and a stats line (tok/s, forwards per block, ms per forward, peak VRAM). Flags it does not know are passed to the engine.

| Flag | Default | Effect |
|---|---|---|
| `--steps N` | 64 | Denoising steps per block. 32 is faster at similar quality per the lab. |
| `--seed N` | 1973 | RNG seed. |
| `--max-new N` | 2048 | Maximum new tokens. |
| `--ctx N` | 4096 | Context length to allocate. |
| `--kv-fp8` | off | fp8 KV cache: halves KV memory, so ~10.2k context instead of ~5.1k (GPTQ: ~9.6k instead of ~4.7k, SVDQ: ~6.9k instead of ~3.4k). |
| `--no-a8` (alias `--a16`) | int8 on | fp16 activations instead of int8, in the output head and the GPTQ trunk. The Orbit and SVDQ trunks always run int4. `--a8` is accepted and does nothing. |
| `--acc32` | fp16 accumulate | fp32 accumulation in the GEMMs (slower). |

The raw engine takes more options (`--stable-stop`, `--temperature`, `--top-p`, `--end-id`, ...), see `src/main.cpp`:

```sh
build/flung_engine out/flung8b.eng [--steps 64|32] [--seed N] [--max-new N] [--ctx N] \
    [--acc32] [--kv-fp8] [--no-a8] < ids.txt   # one prompt of token ids per line, one JSON result per line
```

**Remote build.** If the GPU box is a different machine, `FLUNG_HOST=user@host ./sync.sh 'ninja -C build'` rsyncs the repo (without models, golden, eval, venvs) and runs the command there. `FLUNG_REMOTE_PATH` optionally sets the remote `PATH`.

## Weight versions

Four sets of 4-bit weights for the same model. Orbit (the default) takes the least time per forward and the least VRAM, needs no calibration data, and over all 764 problems scores the same as GPTQ v1. It also recalls facts from further back in a long prompt than GPTQ v1 and SVDQ ([table](RESULTS.md#recall-in-long-prompts)). **GPTQ v1** stays closest to the original model step by step (same token 95.3% of the time, against 93.0% for Orbit). SVDQ was the default before Orbit. Orbit was not run on the L4.

| | GPTQ v1 | GPTQ v2 | SVDQ | Orbit (default) |
|---|---|---|---|---|
| Engine file on [Hugging Face](https://huggingface.co/ElectricGoal/flung-8b-engine) | `flung8b_gptq.eng` (4.61 GB) | `flung8b_gptq_v2.eng` (4.61 GB) | `flung8b_svdq.eng` (5.28 GB) | `flung8b_orbit.eng` (4.46 GB) |
| Weights only, for converting | `gptq/` | `gptq_v2/` | `svdq/` | not needed |
| Calibrated on | 6 prompts, 2 of them GSM8K training questions | 256 prompts (general, math, code), none from a benchmark used here | same 256 prompts | nothing |
| Activations | int8 | int8 | int4, plus a rank-128 fp16 branch | int4, after a fixed rotation |
| HumanEval / GSM8K | 69.2 / 89.2 | 66.5 / 88.9 | 65.4 / 88.6 | 68.5 / 88.0 |
| MBPP / SVAMP | 67.7 / 85.4 | 66.9 / 85.8 | 66.6 / 87.8 | 67.8 / 87.0 |
| All 764 problems | 78.3 | 77.5 | 77.6 | 78.3 |
| Minus v1 (95% CI) | | -0.8 (-2.0 to +0.5) | -0.6 (-2.2 to +0.9) | 0.0 (-1.4 to +1.5) |
| Time per forward, RTX 4060 | 33.2 ms | 33.3 ms | 28.3 ms | 22.0 ms |
| Speed on the RTX 4060, HumanEval / GSM8K | 181 / 134 tok/s | not run | 189 / 145 tok/s | 232 / 167 tok/s |
| Speed on the RTX 4060, MBPP / SVAMP | 111 / 114 tok/s | not run | 99 / 125 tok/s | 156 / 142 tok/s |
| VRAM on the RTX 4060 | 6981 MB | not run | 7650 MB | 6821 MB |
| Time per forward, L4 | 25.0 ms | 25.5 ms | 24.5 ms | not run |
| Speed on an L4, HumanEval / GSM8K | 231 / 170 tok/s | 233 / 176 tok/s | 216 / 169 tok/s | not run |
| Speed on an L4, MBPP / SVAMP | 147 / 144 tok/s | 146 / 143 tok/s | 117 / 142 tok/s | not run |
| VRAM on an L4 | 7040 MB | 7040 MB | 7709 MB | not run |

Orbit is [OrbitQuant](https://arxiv.org/abs/2607.02461) adapted to integer tensor cores; [ORBITQUANT.md](ORBITQUANT.md) has the design and how it was chosen. The two GPTQ versions differ only in calibration: the sample prompts used to decide how each weight is rounded. Size, speed and file format are the same. The v2 exams ran on an L4 only. Scores: 64 steps, 8 seeds, 6,112 answers per set. Details: [RESULTS.md](RESULTS.md#weight-versions).

To use another version, download its engine file. You also need the tokenizer from Option A above:

```sh
hf download ElectricGoal/flung-8b-engine flung8b_gptq.eng --local-dir out      # or flung8b_gptq_v2.eng, flung8b_svdq.eng
python tools/flung "..." --engine out/flung8b_gptq.eng
```

Or convert it yourself, with the original model from Option B:

```sh
# GPTQ v1 (5.4 GB download)
hf download ElectricGoal/flung-8b-engine --include "gptq/*" --local-dir golden/quant
python tools/convert.py models/flung-8b out/flung8b_gptq.eng --gptq golden/quant/gptq

# GPTQ v2 (5.4 GB download)
hf download ElectricGoal/flung-8b-engine --include "gptq_v2/*" --local-dir golden/quant
python tools/convert.py models/flung-8b out/flung8b_gptq_v2.eng --gptq golden/quant/gptq_v2

# SVDQ (6 GB download)
hf download ElectricGoal/flung-8b-engine --include "svdq/*" --local-dir golden/quant
python tools/convert.py models/flung-8b out/flung8b_svdq.eng --svdq golden/quant/svdq
```

## Where the files are

| File | Where to get it |
|---|---|
| Engine files `flung8b_orbit.eng` (default), `flung8b_svdq.eng`, `flung8b_gptq.eng`, `flung8b_gptq_v2.eng`, `flung8b_w8.eng` (8-bit control) | [Hugging Face](https://huggingface.co/ElectricGoal/flung-8b-engine) |
| 4-bit weights `gptq/`, `gptq_v2/`, `svdq/` | [Hugging Face](https://huggingface.co/ElectricGoal/flung-8b-engine/tree/main) |
| Original model, its code and tokenizer | [black-forest-labs/flung-8b](https://huggingface.co/black-forest-labs/flung-8b) |
| Every benchmark reply | this repo, `eval/results/` |
| Calibration prompts and layer errors of GPTQ v2 and SVDQ | this repo, `golden/quant/refit/` |
| Golden tensor dumps (many GB, not published) | make them with `python ref/golden.py`, see [golden/README.md](golden/README.md) |
| Mixed-precision engines mix05, qp, pd (not published, no gain) | rebuild commands in [RESULTS.md](RESULTS.md) |

## How it works

- **4-bit trunk.** Trunk weights are W4, the head and input projection are W8. This is what takes 18 GB down to 4.46 GB (4.61 GB with GPTQ, 5.28 GB with SVDQ).
- **Small whole-number activations.** All four trunk linears (qkv, proj, mlp0, mlp2) run on integer tensor cores. Orbit, the default, first rotates each input with a fixed permutation, signs and a Hadamard transform. That spreads outlier channels over all values, so one scale per token and one fixed int4 grid are enough (W4A4), and nothing has to be calibrated. SVDQ uses int4 activations in groups of 64, plus a rank-128 fp16 branch that makes up for part of the rounding error. GPTQ uses int8 activations (W4A8) in groups of 128. With those two, each group has its own scale per token, so outlier channels only affect their own group. The output head runs on int8 tensor cores with all of them.
- **Less memory traffic.** A block is only 128 tokens, so reading the weights is a large part of a forward. The output head notes the best score of every 128 vocabulary entries, and the sampler opens only the chunks it needs. For Orbit and SVDQ, weights go from memory straight to registers, and quantizing, LN and SwiGLU are merged into the GEMM kernels, together with Orbit's rotation or SVDQ's low-rank branch. Orbit's GEMM reads only 4-bit codes: it has no group scales, zero points or low-rank branch. The full list is in [RESULTS.md](RESULTS.md#how-the-engine-is-made-fast).
- **Precomputed modulation.** The time-conditioning tables are computed once per (steps, step) at conversion time and stored in the engine file.
- **Pre-normalized fp16 embedding**, stored in the file.
- **fp8 KV cache** (optional) to stretch context, since the KV cache is what limits it on 8 GB.
- **CUDA graphs** for the forward pass, and a sampler on the GPU (Philox noise, SDE backtrack, sparse top-p clean estimate with dense fallback).

Details and diagrams are on the [project site](https://electricgoal.github.io/flung_infer_engine/); design notes are in [PLAN.md](PLAN.md), [SAMPLER_NOTES.md](SAMPLER_NOTES.md) and [ORBITQUANT.md](ORBITQUANT.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Kernels (`gemm.cu`, `gemm_a8.cu`, `gemm_a4.cu` for SVDQ, `gemm_orbit.cu` for Orbit, `head.cu` for the output head, `attn.cu`, `ops.cu`, `sampler.cu`), Ops (`flung_ops.*`), the FLUNG model and sampler loop (`engine.cu`), the engine-file loader (`weights.*`), `main.cpp` (`flung_engine`) |
| `src/rt/` | Model-agnostic runtime: Op registry, init forward, graph regions, side streams, trace (see [Engine structure](#engine-structure)) |
| `tools/` | `convert.py` (checkpoint -> engine file), `orbit.py` (Orbit's rotation and grids), `check_convert.py`, `flung` (chat CLI) |
| `src/zaya*`, `tools/convert_zaya.py`, `tools/zaya`, `ref/zaya_ref.py`, `eval/zaya_eval.py`, `eval/zaya/` | ZAYA1.5-8B-Diffusion: kernels and engine (`zaya_engine`), converter, chat CLI, bf16 reference and fake-quantization study, exams, study notes and logs |
| `tests/` | GEMM unit test, kernel parity, golden replay, benchmarks and profiling helpers |
| `eval/` | GSM8K / HumanEval / MBPP / SVAMP harness and recorded results, see [eval/README.md](eval/README.md) |
| `ref/` | Python bf16 reference, quantization study, the GPTQ v2 / SVDQ quantizer (`svdq.py`, `svdq_run.py`) and recipe generators |
| `golden/` | Manifests of the recorded bf16 reference runs, and quantization data (the tensor dumps are not in git, see [Where the files are](#where-the-files-are)) |
| `recipes/` | Mixed-precision recipes |
| `docs/` | Source of the project site (GitHub Pages) |
| `sync.sh` | Remote build helper (see above) |

## Engine structure

The engine follows the design of [WeaveLayer](https://arxiv.org/abs/2612.03253) (sections 3.3 to 3.5):

- **The code is the IR.** `Engine::trunk` in `src/engine.cu` is FLUNG written as a flat sequence of `rt.op<T>(id, params...)(inputs...)` calls. Each Op in `src/flung_ops.h` wraps one kernel call, such as a W4A8 or a W4A4 linear. It takes its parameters once and its tensors on every call, and it allocates its own output by name.
- **Init by one forward.** The constructor runs every Op once, eagerly, at the largest block (128 rows) on dummy inputs. That builds the Ops and their buffers, creates the side stream and (with `FLUNG_AUTOTUNE=1`) autotunes split-K for each GEMM shape. `freeze()` then zeroes all state and fixes every address.
- **Region markers.** `region_begin/region_end` wrap the trunk in two CUDA graphs, `clean` and `denoise`. Each is captured on first use and replayed after that. `fork/fork_end/wait` draws the arrival noise on a side stream while the forward runs.
- **Trace.** `FLUNG_TRACE=file` writes the dataflow graph recorded on the init forward, one line per Op call (`l0.qkv  LinearW4A8  in=[a8.act,a8.scale,a8.gsum]  out=[c]`).

Split-K autotuning reorders the fp32 sums, so it is off by default to keep output identical to the recorded evals.

## Testing and evaluation

```sh
python tests/make_gemm_case.py out/g4.bin 3584 3584 4 && build/test_gemm out/g4.bin 4 1   # GEMM unit test
python tests/make_gemm_case.py out/a4.bin 3584 3584 4 128 && build/test_gemm_a4 out/a4.bin 1  # same for SVDQ's int4 GEMM
python tests/make_orbit_case.py out/o.bin 3584 9600 4 1 2 && build/test_orbit out/o.bin 2     # same for Orbit's GEMM
python tools/orbit.py                                                                     # Orbit's rotation and grids, self-test
FLUNG_DUMP=out/dump.bin build/flung_engine out/flung8b_gptq.eng --max-new 1 < ids.txt     # per-layer dump
python tests/parity_layers.py models/flung-8b out/flung8b_gptq.eng out/dump.bin "$(cat ids.txt)" # parity vs fp32 CPU reference (GPTQ and RTN files)
tests/replay_golden.sh natalia_s64          # replay vs golden/<run> (teacher-forced + free), needs the golden dumps
tests/forced_all.sh out/flung8b.eng         # teacher-forced agreement over all 8 golden runs
tests/a8_gemm_check.sh                      # W4A8 GEMM vs reference + speed
tests/long_context.sh 150 [--no-a8|--kv-fp8]  # needle in a ~3.8k-token prompt
FLUNG_PROFILE=1 build/flung_engine out/flung8b.eng < ids.txt                              # per-op ms per forward
FLUNG_TRACE=out/trace.txt build/flung_engine out/flung8b.eng --max-new 1 < ids.txt   # op graph of the init forward
FLUNG_AUTOTUNE=1 build/flung_engine out/flung8b.eng < ids.txt                             # split-K picked per GEMM shape
```

Test scripts pass extra args to `flung_engine`, so they use the defaults unless told otherwise. The task evals (GSM8K, HumanEval, MBPP, SVAMP, 3 seeds, paired comparisons) are documented in [eval/README.md](eval/README.md); results are in [RESULTS.md](RESULTS.md).

## Limitations

- Built and tuned on one GPU (NVIDIA RTX 4060, 8 GB VRAM, sm_89, in a laptop with 16 GB RAM) with nvcc 13.5. It also runs on an NVIDIA L4 (sm_89, CUDA 13.0), where the weight versions were compared. Nothing else is tested.
- HumanEval is 2.2 pt under the lab number (68.5 vs 70.7, 8 seeds). The original bf16 model is also under it in my setup (68.9 vs 70.7), and the engine is not measurably below that. The lab's exact prompt and extraction are not published, so I could not close it.
- Orbit, the default, was measured on the RTX 4060 only. Step by step it picks the same token as the original a little less often than GPTQ v1 (93.0% against 95.3%), and its blocks take about 3 more forwards to settle.
- W4 free-run trajectories diverge from bf16 earlier than a W8 trunk does, and throughput swings with when the stable-stop rule fires.
- Some HumanEval failures are garbled code (for example `range(1 1)`). The original bf16 model does this too.

## Pinned versions

nvcc 13.5 (CUDA UMD 13.5, driver 620.85.02), torch 2.15.0+cu132, tokenizers 0.23.3, jinja2 3.1.6 (Python 3.14), model sha256 `44328d16...a43e`, default seed 1973.

## License and attribution

- Model weights: FLUNG 8B by Black Forest Labs, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They are not redistributed in this repo; the converted engine files and 4-bit weights on [Hugging Face](https://huggingface.co/ElectricGoal/flung-8b-engine) are shared under the same license, non-commercial only.
- Tokenizer: Qwen3's, Apache 2.0.
- ZAYA1.5-8B-Diffusion by Zyphra, [Apache 2.0](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion). Its weights are not in this repo; the converted engine file is on [Hugging Face](https://huggingface.co/ElectricGoal/zaya1.5-8b-diffusion-engine) under the same license.
- Calibration prompts in `golden/quant/refit/calib_mixed_prompts.jsonl`: picked from [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (Databricks, CC BY-SA 3.0), [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) (MIT) and [CodeAlpaca 20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) (CC BY 4.0); each keeps its license.
- Paper: Abdessaied et al., *Towards Training Your Language Flow Model from Scratch*, 2026, arXiv:2612.06003.
- Orbit follows OrbitQuant, arXiv:2607.02461; SVDQ follows SVDQuant, arXiv:2411.05007.
