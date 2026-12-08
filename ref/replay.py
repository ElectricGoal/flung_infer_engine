"""Layer-major teacher-forced replay of recorded sampler runs (for the quant study).

Given golden runs (prompt, committed blocks, and every denoise step's x_in / sigma / t_next / hint),
the cache and every step input are fixed, so all passes can be pushed through the trunk one layer
at a time: each layer's weights are read once per configuration and applied to all steps of all
runs (denoise steps of one block are batched). Block math is the official `FlungBlock.forward`
(mod included), embedding / time conditioning / head are the official `FlungModel` methods.

A config is a `Hooks` object: `weight(layer, name, w)`, `act(layer, name, x)`, `kv(layer, k, v)`,
`head(w)`, and optional `calib(layer, worker, passes)` run before a layer's weights are finalised
(AWQ / GPTQ need the layer's inputs from the current quantized stream).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open

from stream_model import LINEAR_OF, TRUNK

MICRO = 16  # denoise steps per micro-batch


@dataclass
class Run:
    name: str
    prompt_ids: list[int]
    pad: int
    blocks: list[list[int]]  # committed ids per reply block
    steps: list[dict]  # block, sigma, t_next, positions, x_in [L,D], hint [L,D], argmax (golden)


def load_run(d: Path, max_steps_per_block: int | None = None, stride: int = 1) -> Run:
    m = json.loads((d / "manifest.json").read_text())
    steps = []
    with safe_open(str(d / "steps.safetensors"), framework="pt") as f:
        prev_x0 = {}
        for i, s in enumerate(m["steps"]):
            x_in = f.get_tensor(f"s{i:04d}.x_in")
            hint = prev_x0.get(s["block"], torch.zeros_like(x_in))
            x0 = f.get_tensor(f"s{i:04d}.x0") if f"s{i:04d}.x0" in f.keys() else None
            st = {**s, "x_in": x_in, "hint": hint, "argmax": f.get_tensor(f"s{i:04d}.argmax"), "x0": x0}
            if x0 is not None:
                prev_x0[s["block"]] = x0
            steps.append(st)
    if stride > 1:
        steps = [s for s in steps if s["step"] % stride == 0]
    if max_steps_per_block:
        steps = [s for s in steps if s["step"] < max_steps_per_block]
    return Run(d.name, m["prompt_ids"], m["pad"], [b["ids"] for b in m["blocks"]], steps)


@dataclass
class Hooks:
    weight: object = None  # (layer, name, w bf16) -> w
    act: object = None  # (layer, name, x) -> x   (input of a trunk linear)
    kv: object = None  # (layer, k, v) -> (k, v)  (K/V written by clean passes)
    head: object = None  # (w) -> w   (output head weight)
    calib: object = None  # (layer, run_layer_fn) -> None, before weight() is used
    observe: object = None  # (layer, name, x) -> None  (stats, bf16 run)
    post_layer: object = None  # (layer, replay) -> None, after the layer ran (calibration)
    extra: dict = field(default_factory=dict)


class Replay:
    def __init__(self, model, mf, gf, path: Path, device="cuda"):
        cfg = model.config
        self.model, self.gf, self.dev, self.depth = model, gf, device, cfg.depth
        self.f = safe_open(str(path), framework="pt", device="cpu")
        with torch.device("meta"):
            w = mf.FlungBlock(cfg.d_model, cfg.n_heads, mlp_ratio=cfg.mlp_ratio, swiglu_mult=cfg.swiglu_mult,
                              mlp_type=cfg.mlp_type, linear_bias=cfg.linear_bias, trunk_init="none")
        self.worker = w.to_empty(device=device).to(torch.bfloat16)
        self.names = [n for n, _ in self.worker.named_parameters()]
        self.layer, self.hooks = 0, Hooks()
        for name, mod in LINEAR_OF.items():
            self.worker.get_submodule(mod).register_forward_pre_hook(self._make_pre(name))
        self.head_w = model.output_head.proj.weight.data

    def _make_pre(self, name):
        def pre(mod, args):
            x = args[0]
            if self.hooks.observe is not None:
                self.hooks.observe(self.layer, name, x)
            if self.hooks.act is not None:
                return (self.hooks.act(self.layer, name, x),)
        return pre

    def load_layer(self, i: int, transform: bool = True):
        self.layer = i
        for n in self.names:
            self.worker.get_parameter(n).data.copy_(self.f.get_tensor(f"blocks.{i}.{n}"))
        if transform and self.hooks.weight is not None:
            for n in TRUNK:
                p = self.worker.get_parameter(n)
                p.data.copy_(self.hooks.weight(i, n, p.data))

    # -- pass construction ---------------------------------------------------------------------
    def _passes(self, run: Run):
        """[(kind, payload)] in cache order; inputs are built lazily at layer 0."""
        m, dev = self.model, self.dev
        prompt = torch.tensor(run.prompt_ids, device=dev)
        out, start = [], 0
        while start < len(run.prompt_ids):
            end = min(len(run.prompt_ids), start + 128 - (run.pad + start) % 128)
            out.append(("clean", prompt[start:end], torch.arange(run.pad + start, run.pad + end, device=dev)))
            start = end
        for b, ids in enumerate(run.blocks):
            st = [s for s in run.steps if s["block"] == b]
            p0, p1 = st[0]["positions"] if st else (None, None)
            if st:
                out.append(("denoise", st, torch.arange(p0, p1, device=dev)))
            if b + 1 < len(run.blocks):
                out.append(("clean", torch.tensor(ids, device=dev), torch.arange(p0, p1, device=dev)))
        return out

    def _init_state(self, kind, payload, pos):
        m = self.model
        if kind == "clean":
            x = m.clean_state_from_ids(payload[None])
            sigma = torch.zeros(1, pos.numel(), device=self.dev)
            return {"h": m.input_head(m._embed_inputs(x, x)), "c": m._time_cond(sigma, None),
                    "pe": m.rope(1, pos.numel(), pos[None], self.dev)}
        L = pos.numel()
        x = torch.stack([s["x_in"] for s in payload]).to(self.dev)
        hint = torch.stack([s["hint"] for s in payload]).to(self.dev)
        sig = torch.tensor([s["sigma"] for s in payload], device=self.dev)[:, None].expand(-1, L).contiguous()
        tr = torch.tensor([s["t_next"] for s in payload], device=self.dev)[:, None].expand(-1, L).contiguous()
        hs, cs = [], []
        for i in range(0, len(payload), MICRO):  # self_cond_proj in micro-batches too
            hs.append(m.input_head(m._embed_inputs(x[i:i + MICRO], hint[i:i + MICRO])))
            cs.append(m._time_cond(sig[i:i + MICRO], tr[i:i + MICRO]))
        return {"h": torch.cat(hs), "c": torch.cat(cs), "pe": m.rope(1, L, pos[None], self.dev)}

    def _layer(self, states):
        """Run the loaded layer over every pass of every run (cache order within a run)."""
        for passes in states:
            kc = vc = None
            for p in passes:
                past = None if kc is None else (kc, vc)
                if p["kind"] == "clean":
                    h, (k, v) = self.worker(p["h"], p["c"], p["pe"], past_kv=past, return_kv=True)
                    if self.hooks.kv is not None:
                        k, v = self.hooks.kv(self.layer, k, v)
                    kc = k if kc is None else torch.cat([kc, k], 2)
                    vc = v if vc is None else torch.cat([vc, v], 2)
                    p["new_h"] = h
                else:
                    outs = []
                    for i in range(0, p["h"].shape[0], MICRO):
                        hb = p["h"][i:i + MICRO]
                        pb = None if past is None else (past[0].expand(hb.shape[0], -1, -1, -1),
                                                        past[1].expand(hb.shape[0], -1, -1, -1))
                        outs.append(self.worker(hb, p["c"][i:i + MICRO], p["pe"], past_kv=pb))
                    p["new_h"] = torch.cat(outs)

    @torch.no_grad()
    def run(self, runs: list[Run], hooks: Hooks, keep_logits: bool = False, outputs: bool = True):
        """Replay all runs under `hooks`. Returns per run a list (one per denoise step) of
        dicts: argmax [L] (cpu int), top5_idx, x0 [L,D] (cpu fp32), optionally logits."""
        self.hooks = hooks
        with torch.autocast("cuda", dtype=torch.bfloat16):
            states = []
            for r in runs:
                passes = []
                for kind, payload, pos in self._passes(r):
                    passes.append({"kind": kind, **self._init_state(kind, payload, pos)})
                states.append(passes)
            for i in range(self.depth):
                self.load_layer(i, transform=hooks.calib is None)
                if hooks.calib is not None:
                    hooks.calib(i, self, states)  # may observe inputs, then sets final weights
                self._layer(states)
                if hooks.post_layer is not None:
                    hooks.post_layer(i, self)
                for passes in states:
                    for p in passes:
                        p["h"] = p.pop("new_h")
            if not outputs:
                self.hooks = Hooks()
                return None
            head_w = self.head_w if hooks.head is None else hooks.head(self.head_w).to(self.head_w.dtype)
            results = []
            for passes in states:
                res = []
                for p in passes:
                    if p["kind"] != "denoise":
                        continue
                    for h in p["h"]:
                        hn = self.model.norm_out(h[None])
                        logits = torch.nn.functional.linear(self.model.output_head.norm(hn), head_w,
                                                            self.model.output_head.proj.bias)
                        x0 = self.gf.clean_estimate(self.model, logits, 0.3, 0.9)
                        lf = logits[0].float()
                        d = {"argmax": lf.argmax(-1).cpu(), "top5_idx": lf.topk(5, -1).indices.cpu(),
                             "x0": x0[0].float().cpu()}
                        if keep_logits:
                            d["logits"] = lf.cpu()
                        res.append(d)
                results.append(res)
        self.hooks = Hooks()
        return results


def compare(runs: list[Run], ref: list[list[dict]], test: list[list[dict]]) -> dict:
    """Per-step argmax agreement and x0 cosine of `test` vs `ref`, bucketed by the step's position in
    its block (early / mid / late third of the steps that block actually ran; blocks stop early)."""
    buckets = {"early": [], "mid": [], "late": []}
    for r, rr, tt in zip(runs, ref, test):
        nrun = {}
        for s in r.steps:
            nrun[s["block"]] = max(nrun.get(s["block"], 0), s["step"] + 1)
        for s, a, b in zip(r.steps, rr, tt):
            frac = s["step"] / nrun[s["block"]]
            key = "early" if frac < 1 / 3 else ("mid" if frac < 2 / 3 else "late")
            agree = (a["argmax"] == b["argmax"]).float().mean().item()
            if a.get("x0") is not None and b.get("x0") is not None:
                cos = torch.nn.functional.cosine_similarity(a["x0"].float(), b["x0"].float(), dim=-1).mean().item()
            else:
                cos = float("nan")
            buckets[key].append((agree, cos))
    out = {}
    for k, v in list(buckets.items()) + [("all", [x for v in buckets.values() for x in v])]:
        if v:
            cs = [c for _, c in v if c == c]  # skip steps without x0
            out[k] = {"argmax_agree": sum(a for a, _ in v) / len(v),
                      "x0_cos": sum(cs) / len(cs) if cs else float("nan"), "n": len(v)}
    return out
