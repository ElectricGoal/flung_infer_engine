#!/usr/bin/env python3
"""ZAYA1.5-8B-Diffusion (bf16 shards + draft-heads.safetensors) -> one engine file, quantized with Orbit.

Same file format and packers as tools/convert.py (FLUNGENG v1, config.model = "zaya"). What is stored how:
  layers.L.qkv       rows [q 1024 | k 256 | v_current 128 | v_delayed 128], K 2048: int8 asymmetric RTN in groups of 128
                     with fp16 activations (gemm.cu, default; --attn rtn8), or Orbit W4A4 / W4A8 (--attn orbit4 / orbit8)
  layers.L.o         K 1024, the same as qkv
  layers.L.eE.gate_up Orbit W4A4 with gate and up rows paired per 32 for the GLU epilogue, K 2048
  layers.L.eE.down   Orbit W4A4, K 2048
  router, convolutions, norms, residual scales: fp32 (fc1, fc2, out_proj transposed, [K, N])
  embed              int8 per row (absmax / 127) + fp32 row scales
  head (tied)        int8 asymmetric RTN, groups of 128 along K (gemm.cu), or Orbit W4A4 (--head orbit)
  draft.out          the draft heads' own output layer, Orbit W4A4 (--draft-head rtn8: int8 like the head); it only changes
                     which tokens are drafted, never the output; draft.w1 [V, 256] fp16, draft.w2q [256, V] int8
                     with one scale per vocab column (draft.w2s)
Usage: python tools/convert_zaya.py MODEL_DIR OUT.eng [--attn rtn8|orbit4|orbit8] [--orbit-experts 4|8] [--twice down] [--layers N]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import struct
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orbit as O  # noqa: E402
from convert import GROUP, Writer, dequant, orbit_lut, orbit_quant, pack_a4, pack_frags, pair_rows, quantize_rtn  # noqa: E402


class Shards:
    """name -> fp32 tensor over every *.safetensors in the model dir (plain reads, no mmap)."""

    def __init__(self, model_dir: str):
        self.where = {}
        for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            hdr.pop("__metadata__", None)
            for k, v in hdr.items():
                self.where[k] = (path, 8 + n, v)

    def get(self, name: str) -> torch.Tensor:
        path, base, h = self.where[name]
        a, b = h["data_offsets"]
        if base + b > os.path.getsize(path):
            raise RuntimeError(f"{name} not fully downloaded yet")
        with open(path, "rb") as f:
            f.seek(base + a)
            if h["dtype"] == "BF16":
                raw = np.fromfile(f, dtype=np.uint16, count=(b - a) // 2).astype(np.int32) << 16
                return torch.from_numpy(raw.view(np.float32)).reshape(h["shape"])
            assert h["dtype"] == "F32", (name, h["dtype"])
            return torch.from_numpy(np.fromfile(f, dtype=np.float32, count=(b - a) // 4)).reshape(h["shape"])


def orbit_meta(k: int, abits: int, twice: bool) -> dict:
    m = {"perm": f"orbit.perm.{k}", "sign": f"orbit.sign.{k}", "hlog": O.block_size(k).bit_length() - 1,
         "step": O.uniform_step(4) if abits == 4 else 0.0}
    if twice:
        m |= {"perm2": f"orbit.perm2.{k}", "sign2": f"orbit.sign2.{k}"}
    if abits == 8:
        m["lut"] = orbit_lut()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--attn", default="rtn8", choices=["rtn8", "orbit4", "orbit8"], help="qkv and o: int8 weights + fp16 "
                    "activations, or Orbit with 4- or 8-bit activations (attention is the most sensitive part: eval/zaya/study.md)")
    ap.add_argument("--orbit-experts", type=int, default=4, choices=[4, 8], help="activation bits of the expert linears")
    ap.add_argument("--twice", default="", help="linears with a second rotation round: any of qkv,o,gate_up,down")
    ap.add_argument("--head", default="rtn8", choices=["rtn8", "orbit"], help="the tied output head")
    ap.add_argument("--draft-head", default="orbit", choices=["rtn8", "orbit"], help="the draft heads' output layer")
    ap.add_argument("--layers", type=int, default=None, help="debug: only this many layers")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("CONVERT_THREADS", os.cpu_count() or 8)))
    t0 = time.time()
    hf = json.load(open(os.path.join(args.model_dir, "config.json")))
    st = Shards(args.model_dir)
    L = args.layers or hf["num_hidden_layers"]
    d, V, E, F, R = hf["hidden_size"], hf["vocab_size"], hf["num_experts"], hf["moe_intermediate_size"], hf["router_hidden_size"]
    nh, nkv, hd = hf["num_attention_heads"], hf["num_key_value_heads"], hf["head_dim"]
    assert (d, nh, nkv, hd, F, R, hf["cca_time0"], hf["cca_time1"]) == (2048, 8, 2, 128, 2048, 256, 2, 2), "unsupported dims"
    assert hf["num_experts_per_tok"] == 1 and not hf["attention_bias"] and hf["tie_word_embeddings"]
    rp = hf["rope_parameters"]["hybrid"]
    sf = hf["single_forward"]
    twice = set(filter(None, args.twice.split(",")))
    cfg = {"model": "zaya", "d_model": d, "depth": L, "vocab_size": V, "n_heads": nh, "n_kv_heads": nkv, "head_dim": hd,
           "n_experts": E, "ffn": F, "router_hidden": R, "rope_theta": rp["rope_theta"],
           "rotary_dim": int(hd * rp["partial_rotary_factor"]), "rms_eps": hf["rms_norm_eps"],
           "block_size": sf["block_size"], "mask_token_id": sf["mask_token_id"], "markov_rank": sf["markov_rank"],
           "draft_temperature_scale": sf.get("draft_temperature_scale", 0.6), "eos": [1, 106]}

    tensors, linears = [], {}

    def add(name, dtype, shape):
        size = {"u8": 1, "f16": 2, "f32": 4, "i32": 4}[dtype] * int(np.prod(shape))
        tensors.append((name, dtype, list(shape), size))

    def add_orbit(name, n, k, abits, tw):
        linears[name] = {"bits": 4, "abits": abits, "N": n, "K": k, "group": 0, "orbit": orbit_meta(k, abits, tw)}
        add(f"{name}.qweight", "u8", [n * k // 2])
        add(f"{name}.wc", "f32", [n, 2])

    def add_rtn8(name, n, k):
        linears[name] = {"bits": 8, "N": n, "K": k, "group": GROUP}
        add(f"{name}.qweight", "u8", [n * k])
        add(f"{name}.scale", "f16", [k // GROUP, n])
        add(f"{name}.min", "f16", [k // GROUP, n])

    add("embed.q", "u8", [V, d])
    add("embed.s", "f32", [V])
    add("in_scale", "f32", [d])
    add("in_bias", "f32", [d])
    for l in range(L):
        p = f"layers.{l}."
        for n in ("ln1", "ln2"):
            add(p + n, "f32", [d])
        for n, (rows, k) in {"qkv": (nh * hd + nkv * hd * 2, d), "o": (d, nh * hd)}.items():
            if args.attn == "rtn8":
                add_rtn8(p + n, rows, k)
            else:
                add_orbit(p + n, rows, k, int(args.attn[-1]), n in twice)
        c = (nh + nkv) * hd
        add(p + "conv.dw", "f32", [c, 2])
        add(p + "conv.dw_b", "f32", [c])
        add(p + "conv.g", "f32", [c, hd, 2])
        add(p + "conv.g_b", "f32", [c])
        add(p + "temp", "f32", [nkv])
        add(p + "res1", "f32", [4, d])
        add(p + "res2", "f32", [4, d])
        add(p + "router.down", "f32", [R, d])
        add(p + "router.down_b", "f32", [R])
        add(p + "router.eda", "f32", [R])
        add(p + "router.norm", "f32", [R])
        for n in ("fc1", "fc2"):
            add(p + f"router.{n}_t", "f32", [R, R])
            add(p + f"router.{n}_b", "f32", [R])
        add(p + "router.out_t", "f32", [R, E + 1])
        add(p + "router.bias", "f32", [E + 1])
        for e in range(E):
            add_orbit(p + f"e{e}.gate_up", 2 * F, d, args.orbit_experts, "gate_up" in twice)
            add_orbit(p + f"e{e}.down", d, F, args.orbit_experts, "down" in twice)
    add("final_norm", "f32", [d])
    for name, kind in (("head", args.head), ("draft.out", args.draft_head)):
        if kind == "orbit":
            add_orbit(name, V, d, 4, False)
        else:
            add_rtn8(name, V, d)
    add("draft.w1", "f16", [V, cfg["markov_rank"]])
    add("draft.w2q", "u8", [cfg["markov_rank"], V])
    add("draft.w2s", "f32", [V])
    for k in (d, nh * hd):
        add(f"orbit.perm.{k}", "i32", [k])
        add(f"orbit.sign.{k}", "f32", [k])
        if twice:
            add(f"orbit.perm2.{k}", "i32", [k])
            add(f"orbit.sign2.{k}", "f32", [k])
    w = Writer(args.out, {"config": cfg, "linears": linears, "group": GROUP}, tensors)

    def put_orbit(name, wt):
        meta = linears[name]
        k = meta["K"]
        r2 = O.rpbh(k, 1) if "perm2" in meta["orbit"] else None
        u, wc, err = orbit_quant(wt, *O.rpbh(k), meta["orbit"].get("lut"), r2)
        w.put(f"{name}.qweight", pack_a4(u))
        w.put(f"{name}.wc", wc)
        return err

    def put_rtn8(name, wt):  # in row chunks: the [V, d] fp32 temporaries of quantize_rtn would not fit in 6 GB
        parts = [quantize_rtn(wt[i:i + 32768], 8) for i in range(0, wt.shape[0], 32768)]
        q, s, m = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts], 1), torch.cat([p[2] for p in parts], 1)
        w.put(f"{name}.qweight", pack_frags(q, 8))
        w.put(f"{name}.scale", s)
        w.put(f"{name}.min", m)
        return float((dequant(q, s, m) - wt).norm() / wt.norm()) if wt.shape[0] <= 4096 else float("nan")

    emb = st.get("model.embed_tokens.weight")
    es = emb.abs().amax(1).clamp(min=1e-30) / 127
    w.put("embed.q", torch.cat([torch.round(emb[i:i + 32768] / es[i:i + 32768, None]).clamp(-127, 127).to(torch.int8)
                                for i in range(0, V, 32768)]).view(torch.uint8))
    w.put("embed.s", es)
    put_rtn8("head", emb) if args.head == "rtn8" else put_orbit("head", emb)
    del emb
    w.put("in_scale", st.get("model.input_hidden_states_scale"))
    w.put("in_bias", st.get("model.input_hidden_states_bias"))
    w.put("final_norm", st.get("model.norm.weight"))
    for l in range(L):
        src, p = f"model.layers.{l}.", f"layers.{l}."
        g = lambda n: st.get(src + n)  # noqa: E731
        w.put(p + "ln1", g("input_layernorm.weight"))
        w.put(p + "ln2", g("post_attention_layernorm.weight"))
        a = "self_attn.qkv_proj."
        put_attn = put_orbit if args.attn != "rtn8" else put_rtn8
        errs = [put_attn(p + "qkv", torch.cat([g(a + n + ".weight") for n in ("q_proj", "k_proj", "v_proj_current", "v_proj_delayed")]))]
        errs.append(put_attn(p + "o", g("self_attn.o_proj.weight")))
        w.put(p + "conv.dw", g(a + "conv_qk_depthwise.weight")[:, 0].contiguous())
        w.put(p + "conv.dw_b", g(a + "conv_qk_depthwise.bias"))
        w.put(p + "conv.g", g(a + "conv_qk_grouped.weight").contiguous())
        w.put(p + "conv.g_b", g(a + "conv_qk_grouped.bias"))
        w.put(p + "temp", g("self_attn.qk_norm.temp"))
        for n, mod in (("res1", "post_attention_residual_scale."), ("res2", "post_mlp_residual_scale.")):
            w.put(p + n, torch.stack([g(mod + x) for x in ("hidden_states_bias", "hidden_states_scale", "residual_bias", "residual_scale")]))
        r = "mlp.gate."
        w.put(p + "router.down", g(r + "down_proj.weight"))
        w.put(p + "router.down_b", g(r + "down_proj.bias"))
        w.put(p + "router.eda", g(r + "router_states_scale") if l else torch.zeros(R))  # layer 0 has no EDA input
        w.put(p + "router.norm", g(r + "router_mlp.norm.weight"))
        for n in ("fc1", "fc2"):
            w.put(p + f"router.{n}_t", g(r + f"router_mlp.{n}.weight").t().contiguous())
            w.put(p + f"router.{n}_b", g(r + f"router_mlp.{n}.bias"))
        w.put(p + "router.out_t", g(r + "router_mlp.out_proj.weight").t().contiguous())
        w.put(p + "router.bias", g(r + "balancing_biases").float())
        gu, dn = g("mlp.experts.gate_up_proj"), g("mlp.experts.down_proj")
        for e in range(E):
            errs.append(put_orbit(p + f"e{e}.gate_up", pair_rows(gu[e])))
            errs.append(put_orbit(p + f"e{e}.down", dn[e]))
        del gu, dn
        print(f"layer {l} relerr qkv {errs[0]:.4f} o {errs[1]:.4f} gate_up {np.mean(errs[2::2]):.4f} down {np.mean(errs[3::2]):.4f} "
              f"[{time.time() - t0:.0f} s]", flush=True)
    do = st.get("diffusion_output_layer.weight")
    put_rtn8("draft.out", do) if args.draft_head == "rtn8" else put_orbit("draft.out", do)
    del do
    w.put("draft.w1", st.get("diffusion_markov_head.w1").half())
    w2 = st.get("diffusion_markov_head.w2")
    w2s = w2.abs().amax(0).clamp(min=1e-30) / 127
    w.put("draft.w2q", torch.round(w2 / w2s).clamp(-127, 127).to(torch.int8).view(torch.uint8))
    w.put("draft.w2s", w2s)
    for k in (d, nh * hd):
        perm, sign = O.rpbh(k)
        w.put(f"orbit.perm.{k}", perm.to(torch.int32))
        w.put(f"orbit.sign.{k}", sign.float())
        if twice:
            p2, s2 = O.rpbh(k, 1)
            w.put(f"orbit.perm2.{k}", p2.to(torch.int32))
            w.put(f"orbit.sign2.{k}", s2.float())
    w.close()
    import resource

    print(f"wrote {args.out} {os.path.getsize(args.out) / 1e9:.3f} GB in {time.time() - t0:.0f} s, "
          f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
