#!/usr/bin/env python3
"""Offline converter: model.safetensors (bf16, 18 GB) -> one engine weight file.

Streams tensor by tensor with plain reads; peak RSS is reported in RESULTS.md.
Format: see PLAN.md "Engine weight format". Usage:
  python tools/convert.py models/flung-8b out/flung8b.eng [--recipe recipe.json] [--gptq golden/quant/gptq]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

MAGIC = b"FLUNGENG"
VERSION = 1
ALIGN = 256
GROUP = 128
STEPS_SETS = (32, 64)
# sampler constants from generation_flung.py (fixed, as trained)
T_MIN, SDE_GAMMA = 0.01, 5.0


# ---------------------------------------------------------------- safetensors (mmap, partial-file friendly)
class SafeTensors:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.base = 8 + n
        self.path = path
        self.size = os.path.getsize(path)

    def get(self, name: str) -> torch.Tensor:
        """fp32 copy of a bf16 tensor."""
        h = self.header[name]
        assert h["dtype"] == "BF16", (name, h["dtype"])
        a, b = h["data_offsets"]
        if self.base + b > self.size:
            raise RuntimeError(f"{name} not fully downloaded yet")
        with open(self.path, "rb") as f:  # plain reads, no mmap: RSS stays the real working set
            f.seek(self.base + a)
            raw = np.fromfile(f, dtype=np.uint16, count=(b - a) // 2).astype(np.int32) << 16
        return torch.from_numpy(raw.view(np.float32)).reshape(h["shape"])


# ---------------------------------------------------------------- quantization + fragment packing
def quantize_rtn(w: torch.Tensor, bits: int):
    """Asymmetric RTN, group 128 along K. w [N, K] fp32 -> q uint8 [N, K], s/m fp16 [K/128, N]; w ~ q*s + m."""
    n, k = w.shape
    g = w.view(n, k // GROUP, GROUP)
    lo, hi = g.amin(-1), g.amax(-1)
    qmax = (1 << bits) - 1
    s = ((hi - lo) / qmax).clamp(min=1e-8).half()
    m = lo.half()
    q = torch.round((g - m.float()[..., None]) / s.float()[..., None]).clamp(0, qmax).to(torch.uint8)
    return q.view(n, k), s.t().contiguous(), m.t().contiguous()


def dequant(q: torch.Tensor, s: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    n, k = q.shape
    return (q.view(n, k // GROUP, GROUP).float() * s.t().float()[..., None] + m.t().float()[..., None]).view(n, k)


def pack_frags(v: torch.Tensor, bits: int) -> torch.Tensor:
    """[N, K] codes (uint8) or fp16 values -> bytes laid out per mma.m16n8k16 B fragment.

    Unit = 32 columns x 32 k; per lane (g = lane/4, tq = lane%4) 8 fragments f = ks*4 + nf with
    column n = nf*8 + g and values b0,b1,b2,b3 = W[n][ks*16 + tq*2 + {0,1,8,9}].
    """
    n, k = v.shape
    x = v.reshape(n // 32, 4, 8, k // 32, 2, 2, 4, 2)  # NB nf g KB ks kh tq e
    x = x.permute(0, 3, 2, 6, 4, 1, 5, 7)  # NB KB g tq ks nf kh e  -> [NB, KB, lane, frag, b]
    x = x.reshape(n // 32, k // 32, 32, 8, 4)
    if bits == 16:
        return x.contiguous().view(torch.uint8).reshape(-1)
    if bits == 8:
        return x.contiguous().reshape(-1)
    assert bits == 4
    # word w holds frags (2w, 2w+1); nibble p = e*4 + fb*2 + kh
    x = x.reshape(n // 32, k // 32, 32, 4, 2, 2, 2)  # .. w fb kh e
    x = x.permute(0, 1, 2, 3, 6, 4, 5).reshape(-1, 2).to(torch.int32)  # .. w e fb kh -> nibble pairs
    return (x[:, 0] | (x[:, 1] << 4)).to(torch.uint8)


def unpack_frags(buf: torch.Tensor, n: int, k: int, bits: int) -> torch.Tensor:
    """Inverse of pack_frags (self-check)."""
    if bits == 4:
        b = buf.to(torch.int32)
        x = torch.stack([b & 15, b >> 4], -1).reshape(n // 32, k // 32, 32, 4, 2, 2, 2)  # w e fb kh
        x = x.permute(0, 1, 2, 3, 5, 6, 4).reshape(n // 32, k // 32, 32, 8, 4).to(torch.uint8)
    elif bits == 8:
        x = buf.reshape(n // 32, k // 32, 32, 8, 4)
    else:
        x = buf.view(torch.float16).reshape(n // 32, k // 32, 32, 8, 4)
    x = x.reshape(n // 32, k // 32, 8, 4, 2, 4, 2, 2)  # NB KB g tq ks nf kh e
    return x.permute(0, 5, 2, 1, 4, 6, 3, 7).reshape(n, k)


# ---------------------------------------------------------------- reference math (mirrors modeling_flung.py)
def sinusoidal(t: torch.Tensor, dim: int = 256) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half) / half)
    args = t.float().unsqueeze(-1) * freqs
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def time_mlp(st: SafeTensors, prefix: str, t: torch.Tensor) -> torch.Tensor:
    w1, b1 = st.get(f"{prefix}.mlp.in_layer.weight"), st.get(f"{prefix}.mlp.in_layer.bias")
    w2, b2 = st.get(f"{prefix}.mlp.out_layer.weight"), st.get(f"{prefix}.mlp.out_layer.bias")
    return F.linear(F.silu(F.linear(sinusoidal(t), w1, b1)), w2, b2)


def schedule(steps: int):
    """Per step: (t, s, t_next, a, std) exactly as sample_block / sde_backtrack compute them."""
    ts = torch.linspace(1.0, T_MIN, steps + 1)  # float32, same kernel formula as CUDA
    rows = []
    for i in range(steps):
        t, tn = float(ts[i]), float(ts[i + 1])
        a = min(1.0, max(0.0, 1.0 - SDE_GAMMA * max(0.0, t - tn)))
        s = 1.0 - a * (1.0 - t)
        std = math.sqrt(max(0.0, s * s - (a * t) ** 2))
        rows.append((t, s, tn, a, std))
    return rows


def time_conditions(st: SafeTensors) -> dict[str, torch.Tensor]:
    """c [R, 3584] fp32: one row per (steps, i) with sigma = s (as fp32) and t_ref = t_next, plus clean (t=0)."""
    out = {}
    for steps in STEPS_SETS:
        sch = schedule(steps)
        s = torch.tensor([r[1] for r in sch], dtype=torch.float32)
        tn = torch.tensor([r[2] for r in sch], dtype=torch.float32)
        out[f"s{steps}"] = time_mlp(st, "time_embed", s) + time_mlp(st, "ref_time_embed", tn)
    out["clean"] = time_mlp(st, "time_embed", torch.zeros(1))
    return out


def modulation_rows(st: SafeTensors, layer: int, c: torch.Tensor) -> torch.Tensor:
    """[R, 6, 3584]: shift1, scale1, gate1, shift2, scale2, gate2."""
    sc = F.silu(c)
    m1 = F.linear(sc, st.get(f"blocks.{layer}.mod1.lin.weight"))
    m2 = F.linear(sc, st.get(f"blocks.{layer}.mod2.lin.weight"))
    return torch.cat([m1, m2], -1).view(c.shape[0], 6, -1)


# ---------------------------------------------------------------- layout
def load_config(model_dir: str) -> dict:
    with open(os.path.join(model_dir, "config.json")) as f:
        c = json.load(f)
    return {k: c[k] for k in ("d_model", "depth", "n_heads", "vocab_size", "embed_scale", "rope_theta", "time_embed_dim")}


LINEAR_DEFAULT_BITS = [
    (r"blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.0|mlp\.2)$", 4),
    (r"output_head\.proj$", 8),
    (r"self_cond_proj$", 8),
]


def linear_bits(name: str, recipe: dict) -> int:
    """Per-linear bits: recipe (exact name or regex -> 4|8|16) overrides the defaults. Hook for the recipe."""
    for pat, bits in list(recipe.items()) + LINEAR_DEFAULT_BITS:
        if re.fullmatch(pat, name):
            assert bits in (4, 8, 16), (name, bits)
            return bits
    raise KeyError(name)


def plan_tensors(cfg: dict, st: SafeTensors, recipe: dict):
    """Ordered list of (name, dtype, shape, nbytes) plus linear metadata."""
    d, L, V = cfg["d_model"], cfg["depth"], cfg["vocab_size"]
    tensors, linears = [], {}

    def add(name, dtype, shape):
        size = {"u8": 1, "f16": 2, "f32": 4, "f64": 8}[dtype] * int(np.prod(shape))
        tensors.append((name, dtype, list(shape), size))

    def add_linear(name, n, k):
        bits = linear_bits(name, recipe)
        assert n % 32 == 0 and k % GROUP == 0, (name, n, k)
        linears[name] = {"bits": bits, "N": n, "K": k, "group": GROUP}
        add(f"{name}.qweight", "u8", [n * k * bits // 8])
        if bits < 16:
            add(f"{name}.scale", "f16", [k // GROUP, n])
            add(f"{name}.min", "f16", [k // GROUP, n])

    add("embed", "f16", [V, d])
    add_linear("self_cond_proj", d, 2 * d)
    add("self_cond_proj.bias", "f32", [d])
    for i in range(L):
        add(f"blocks.{i}.q_norm", "f32", [64])
        add(f"blocks.{i}.k_norm", "f32", [64])
        for lin, (n, k) in {"attn.qkv": (3 * d, d), "attn.proj": (d, d), "mlp.0": (2 * 9600, d), "mlp.2": (d, 9600)}.items():
            assert list(st.header[f"blocks.{i}.{lin}.weight"]["shape"]) == [n, k]
            add_linear(f"blocks.{i}.{lin}", n, k)
    add_linear("output_head.proj", V, d)
    add("output_head.bias", "f32", [V])
    for steps in STEPS_SETS:
        add(f"mod.s{steps}", "f16", [steps, L, 6, d])
        add(f"sched.s{steps}", "f64", [steps, 5])
    add("mod.clean", "f16", [1, L, 6, d])
    return tensors, linears


# ---------------------------------------------------------------- conversion
class Writer:
    def __init__(self, path, header: dict, tensors):
        offset = 0
        index = {}
        for name, dtype, shape, nbytes in tensors:
            index[name] = {"dtype": dtype, "shape": shape, "offset": offset, "nbytes": nbytes}
            offset += -(-nbytes // ALIGN) * ALIGN
        header = {**header, "tensors": index}
        blob = json.dumps(header).encode()
        self.data_start = -(-(16 + len(blob)) // 4096) * 4096
        self.index = index
        self.f = open(path, "wb")
        self.f.write(MAGIC + struct.pack("<II", VERSION, len(blob)) + blob)
        self.f.truncate(self.data_start + offset)
        self.done = set()

    def put(self, name: str, t: torch.Tensor):
        e = self.index[name]
        dt = {"u8": torch.uint8, "f16": torch.float16, "f32": torch.float32, "f64": torch.float64}[e["dtype"]]
        assert t.dtype == dt, (name, t.dtype, dt)
        b = t.contiguous().view(torch.uint8).numpy().tobytes() if t.numel() else b""
        assert len(b) == e["nbytes"], (name, len(b), e["nbytes"])
        self.f.seek(self.data_start + e["offset"])
        self.f.write(b)
        self.done.add(name)

    def close(self):
        missing = set(self.index) - self.done
        self.f.close()
        if missing:
            raise RuntimeError(f"tensors not written: {sorted(missing)[:5]} ...")


class Gptq:
    """the GPTQ codes (golden/quant/gptq/L{ii}.safetensors): w = (q - zero) * scale, g128 along K.
    Mapped to the engine form w = q * s + m with s = scale, m = -zero * scale (fp16)."""

    def __init__(self, path: str | None):
        self.path = path

    def get(self, name: str):
        m = re.fullmatch(r"blocks\.(\d+)\.(attn\.qkv|attn\.proj|mlp\.0|mlp\.2)", name)
        if not self.path or not m:
            return None
        from safetensors.torch import load_file

        t = load_file(os.path.join(self.path, f"L{int(m.group(1)):02d}.safetensors"))
        q, sc, z = (t[f"{m.group(2)}.weight.{k}"] for k in ("q", "scale", "zero"))
        s = sc.t().contiguous()
        return q.contiguous(), s, (-(z.float()) * s.float().t()).t().half().contiguous()


def convert_linear(w: Writer, st: SafeTensors, name: str, meta: dict, src: str, gptq: Gptq):
    bits = meta["bits"]
    wt = st.get(src)
    if bits == 16:
        w.put(f"{name}.qweight", pack_frags(wt.half(), 16))
        return 0.0
    pre = gptq.get(name) if bits == 4 else None
    q, s, m = pre if pre is not None else quantize_rtn(wt, bits)
    w.put(f"{name}.qweight", pack_frags(q, bits))
    w.put(f"{name}.scale", s)
    w.put(f"{name}.min", m)
    err = dequant(q, s, m) - wt
    return float(err.norm() / wt.norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--recipe", help="json {linear name or regex: bits}")
    ap.add_argument("--gptq", help="dir with the GPTQ codes L{ii}.safetensors (used for 4-bit trunk linears)")
    ap.add_argument("--layers", type=int, default=None, help="debug: only convert this many blocks")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 8)

    st = SafeTensors(os.path.join(args.model_dir, "model.safetensors"))
    cfg = load_config(args.model_dir)
    if args.layers:
        cfg["depth"] = args.layers
    recipe = json.load(open(args.recipe)) if args.recipe else {}
    gptq = Gptq(args.gptq)
    tensors, linears = plan_tensors(cfg, st, recipe)
    w = Writer(args.out, {"config": cfg, "linears": linears, "group": GROUP, "steps_sets": list(STEPS_SETS)}, tensors)
    L, d = cfg["depth"], cfg["d_model"]

    e = st.get("embed_table.weight")
    w.put("embed", (F.normalize(e, dim=-1) * cfg["embed_scale"]).half())
    del e
    print("self_cond_proj relerr", convert_linear(w, st, "self_cond_proj", linears["self_cond_proj"], "self_cond_proj.weight", gptq), flush=True)
    w.put("self_cond_proj.bias", st.get("self_cond_proj.bias"))

    conds = time_conditions(st)
    mods = {k: torch.empty(c.shape[0], L, 6, d, dtype=torch.float16) for k, c in conds.items()}
    for i in range(L):
        w.put(f"blocks.{i}.q_norm", st.get(f"blocks.{i}.attn.norm.query_norm.scale"))
        w.put(f"blocks.{i}.k_norm", st.get(f"blocks.{i}.attn.norm.key_norm.scale"))
        errs = []
        for lin in ("attn.qkv", "attn.proj", "mlp.0", "mlp.2"):
            name = f"blocks.{i}.{lin}"
            errs.append(convert_linear(w, st, name, linears[name], f"{name}.weight", gptq))
        for k, c in conds.items():
            rows = modulation_rows(st, i, c)
            assert rows.abs().max() < 6e4, "modulation exceeds fp16 range"
            mods[k][:, i] = rows.half()
        print(f"block {i} relerr " + " ".join(f"{x:.4f}" for x in errs), flush=True)
    for steps in STEPS_SETS:
        w.put(f"mod.s{steps}", mods[f"s{steps}"])
        w.put(f"sched.s{steps}", torch.tensor(schedule(steps), dtype=torch.float64))
    w.put("mod.clean", mods["clean"])
    print("head relerr", convert_linear(w, st, "output_head.proj", linears["output_head.proj"], "output_head.proj.weight", gptq), flush=True)
    w.put("output_head.bias", st.get("output_head.proj.bias"))
    w.close()
    print("wrote", args.out, os.path.getsize(args.out) / 1e9, "GB")


if __name__ == "__main__":
    sys.exit(main())
