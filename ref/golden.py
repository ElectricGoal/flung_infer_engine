"""Golden dumps from the streamed bf16 reference (official sampler, unchanged, instrumented).

Instrumentation only wraps module-level functions of the official `generation_flung` and the
model's forward; it never changes their inputs or outputs. See golden/README.md for the format.

Usage: python ref/golden.py --out golden [--prompts gsm8k0,humaneval0,chat0] [--steps 32,64]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from prompts import CALIB_PROMPTS, GOLDEN_PROMPTS
from stream_model import load_streamed, load_tokenizer

SEED, STABLE_STOP = 1973, 4


class Recorder:
    """Records noise draws, per-step tensors and two per-layer hidden-state passes."""

    def __init__(self, model, state, gf, record_tensors: bool = True):
        self.model, self.state, self.gf, self.rec = model, state, gf, record_tensors
        self.orig = {n: getattr(gf, n) for n in ("noise", "clean_estimate", "sample_block", "run_clean")}
        self.orig_forward = model.forward
        self.reset()

    def reset(self):
        self.noise, self.noise_meta, self.steps, self.blocks = [], [], [], []
        self.block_idx, self.step_in_block, self.draw_in_block = -1, 0, 0
        self.in_block, self.prefill_done = False, False
        self.hidden_denoise, self.hidden_clean, self._layers = None, None, None
        self.fwd_times = []

    # -- patched functions -----------------------------------------------------------------
    def _noise(self, x, gen):
        z = self.orig["noise"](x, gen)
        k = self.draw_in_block
        kind = "init" if k == 0 else ("backtrack" if k % 2 == 1 else "arrival")
        self.noise_meta.append({"block": self.block_idx, "step": (k - 1) // 2 if k else -1, "kind": kind,
                                "shape": list(z.shape)})
        if self.rec:
            self.noise.append(z[0].float().cpu())
        self.draw_in_block += 1
        return z

    def _clean_estimate(self, model, logits, temperature, top_p):
        x0 = self.orig["clean_estimate"](model, logits, temperature, top_p)
        if self.rec:
            self.steps[-1]["x0"] = x0[0].float().cpu()
        return x0

    def _sample_block(self, *args, **kw):
        self.prefill_done, self.in_block = True, True
        self.block_idx += 1
        self.step_in_block, self.draw_in_block = 0, 0
        ids, n = self.orig["sample_block"](*args, **kw)
        self.blocks.append({"ids": ids[0].tolist(), "nfe": n})
        self.in_block = False
        return ids, n

    def _forward(self, x_t, t, self_cond=None, position_ids=None, decode_caches=None, t_ref=None, **kw):
        denoise = t_ref is not None
        want_layers = (denoise and self.block_idx == 0 and self.step_in_block == 0) or (not self.prefill_done)
        if want_layers and self.rec:
            self._layers = {}
            self.state.on_block = lambda i, h: self._layers.__setitem__(f"h_{i:02d}", h[0].float().cpu())
            hk = [self.model.self_cond_proj.register_forward_hook(lambda m, a, o: self._layers.__setitem__("h_in", o[0].float().cpu())),
                  self.model.norm_out.register_forward_hook(lambda m, a, o: self._layers.__setitem__("h_normout", o[0].float().cpu()))]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.orig_forward(x_t, t, self_cond=self_cond, position_ids=position_ids,
                                decode_caches=decode_caches, t_ref=t_ref, **kw)
        torch.cuda.synchronize()
        self.fwd_times.append(time.perf_counter() - t0)
        if len(self.fwd_times) % 5 == 1:
            print(f"  fwd {len(self.fwd_times)} block {self.block_idx} step {self.step_in_block} "
                  f"alloc {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
        if want_layers and self.rec:
            self.state.on_block = None
            for h in hk:
                h.remove()
            if denoise:
                self.hidden_denoise = self._layers
            else:
                self.hidden_clean = self._layers  # overwritten until prefill ends -> last prefill chunk
                self.hidden_clean_meta = {"positions": position_ids[0].tolist()}
        if denoise:
            logits = out[0][0].float()
            top = logits.topk(5, dim=-1)
            step = {"block": self.block_idx, "step": self.step_in_block, "sigma": float(t[0, 0]),
                    "t_next": float(t_ref[0, 0]), "positions": [int(position_ids[0, 0]), int(position_ids[0, -1]) + 1],
                    "argmax": logits.argmax(-1).int().cpu()}
            if self.rec:
                step.update(x_in=x_t[0].float().cpu(), top5_val=top.values.cpu(), top5_idx=top.indices.int().cpu())
            self.steps.append(step)
            self.step_in_block += 1
        return out

    def __enter__(self):
        self.gf.noise, self.gf.clean_estimate = self._noise, self._clean_estimate
        self.gf.sample_block = self._sample_block
        self.model.forward = self._forward
        return self

    def __exit__(self, *exc):
        for n, f in self.orig.items():
            setattr(self.gf, n, f)
        self.model.forward = self.orig_forward


def save_run(rec: Recorder, out: dict, prompt_ids: list[int], messages, steps: int, d: Path, wall: float):
    d.mkdir(parents=True, exist_ok=True)
    save_file({f"z{i:05d}": z.contiguous() for i, z in enumerate(rec.noise)}, str(d / "noise.safetensors"))
    tens = {}
    for i, s in enumerate(rec.steps):
        for k in ("x_in", "x0", "argmax", "top5_val", "top5_idx"):
            if k in s:
                tens[f"s{i:04d}.{k}"] = s[k].contiguous()
    save_file(tens, str(d / "steps.safetensors"))
    if rec.hidden_denoise:
        save_file(rec.hidden_denoise, str(d / "hidden_denoise_b0s0.safetensors"))
    if rec.hidden_clean:
        save_file(rec.hidden_clean, str(d / "hidden_clean_lastprefill.safetensors"))
    pad = -len(prompt_ids) % 128
    manifest = {
        "messages": messages, "prompt_ids": prompt_ids, "pad": pad,
        "settings": {"steps": steps, "stable_stop": STABLE_STOP, "seed": SEED, "temperature": 0.3, "top_p": 0.9,
                     "max_new_tokens": out["max_new_tokens"]},
        "noise": rec.noise_meta,
        "steps": [{k: v for k, v in s.items() if not isinstance(v, torch.Tensor)} for s in rec.steps],
        "blocks": rec.blocks, "nfe_per_block": out["nfe_per_block"],
        "reply_ids": out["reply_ids"], "text": out["text"],
        "hidden_clean_positions": getattr(rec, "hidden_clean_meta", {}).get("positions"),
        "timing": {"wall_s": wall, "forwards": len(rec.fwd_times),
                   "s_per_forward_median": sorted(rec.fwd_times)[len(rec.fwd_times) // 2],
                   "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30},
    }
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="golden")
    ap.add_argument("--set", choices=["golden", "calib"], default="golden")
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--steps", default="32,64")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--resident", type=int, default=0)
    a = ap.parse_args()
    model, st, (mf, gf, cf) = load_streamed(resident_blocks=a.resident)
    tok = load_tokenizer()
    table = GOLDEN_PROMPTS if a.set == "golden" else CALIB_PROMPTS
    for name in (a.prompts.split(",") if a.prompts else table):
        messages = table[name]
        prompt_ids = model.render(tok, messages).tolist()
        for steps in map(int, a.steps.split(",")):
            d = Path(a.out) / f"{name}_s{steps}"
            if (d / "manifest.json").exists():
                print("skip", d)
                continue
            with Recorder(model, st, gf) as rec:
                t0 = time.perf_counter()
                out = model.generate_chat(messages, tok, steps=steps, stable_stop=STABLE_STOP, seed=SEED,
                                          max_new_tokens=a.max_new_tokens)
                wall = time.perf_counter() - t0
            m = save_run(rec, out, prompt_ids, messages, steps, d, wall)
            print(f"{d}: blocks={len(m['blocks'])} nfe/block={m['nfe_per_block']:.2f} fwd={m['timing']['forwards']} "
                  f"s/fwd={m['timing']['s_per_forward_median']:.2f} peak={m['timing']['peak_vram_gib']:.2f}GiB wall={wall:.0f}s\n{out['text']!r}", flush=True)


if __name__ == "__main__":
    main()
