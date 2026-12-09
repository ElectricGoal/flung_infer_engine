#!/usr/bin/env python3
"""Kernel parity: engine per-layer dump (FLUNG_DUMP) of the first clean prefill chunk vs an fp32 CPU
reference built from the reference FlungBlock with the *same* dequantized engine weights.

  FLUNG_DUMP=out/dump.bin build/flung_engine out/flung8b.eng --max-new 1 < ids.txt
  python tests/parity_layers.py models/flung-8b out/flung8b.eng out/dump.bin "<ids>" [n_layers]
"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import convert as cv
from check_convert import Engine, import_reference

BLK, D = 128, 3584


def lin_weight(eng, name):
    m = eng.h["linears"][name]
    q = cv.unpack_frags(eng.get(f"{name}.qweight").reshape(-1), m["N"], m["K"], m["bits"])
    if m["bits"] == 16:
        return q.float()
    # kernel computes (q*s + m) with one fp16 fma
    n, k = q.shape
    w = q.view(n, k // 128, 128).float() * eng.get(f"{name}.scale").t().float()[..., None] + eng.get(f"{name}.min").t().float()[..., None]
    return w.half().float().view(n, k)


def main(model_dir, eng_path, dump_path, ids, n_layers):
    modeling, _ = import_reference(model_dir)
    eng = Engine(eng_path)
    ids = [int(x) for x in ids.replace(",", " ").split()]
    L = eng.h["config"]["depth"]
    pad = -len(ids) % BLK
    n = min(len(ids), BLK - pad)  # first chunk
    dump = np.fromfile(dump_path, dtype=np.float32)
    hs = torch.from_numpy(dump[: (L + 1) * BLK * D].reshape(L + 1, BLK, D)[:, :n].copy())
    E = eng.get("embed")[torch.tensor(ids[:n])].float()
    x = torch.cat([E, E], -1)
    h = x @ lin_weight(eng, "self_cond_proj").t() + eng.get("self_cond_proj.bias")
    pos = torch.arange(pad, pad + n).float().view(1, n, 1)
    pe = modeling.EmbedND(64, 1e4, [64])(pos)
    mod = eng.get("mod.clean")[0].float()
    rel = lambda a, b: float((a - b).norm() / b.norm())
    print(f"input proj rel {rel(hs[0], h):.2e}")
    h = h[None]
    with torch.no_grad():
        for i in range(min(L, n_layers)):
            blk = modeling.FlungBlock(D, 56)
            blk.attn.qkv.weight.data = lin_weight(eng, f"blocks.{i}.attn.qkv")
            blk.attn.proj.weight.data = lin_weight(eng, f"blocks.{i}.attn.proj")
            blk.mlp[0].weight.data = lin_weight(eng, f"blocks.{i}.mlp.0")
            blk.mlp[2].weight.data = lin_weight(eng, f"blocks.{i}.mlp.2")
            blk.attn.norm.query_norm.scale.data = eng.get(f"blocks.{i}.q_norm")
            blk.attn.norm.key_norm.scale.data = eng.get(f"blocks.{i}.k_norm")
            t = mod[i]
            blk.mod1.forward = lambda _c, t=t: (t[0], t[1], t[2])
            blk.mod2.forward = lambda _c, t=t: (t[3], t[4], t[5])
            h = blk(h, None, pe)
            got = hs[i + 1]
            print(f"layer {i:2d} rel {rel(got, h[0]):.2e}  cos {float(torch.nn.functional.cosine_similarity(got.flatten(), h[0].flatten(), dim=0)):.6f}", flush=True)
            h = got[None].clone()  # re-anchor on the engine state: per-layer (not accumulated) error


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 999)
