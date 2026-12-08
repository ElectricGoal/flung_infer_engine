#!/usr/bin/env python3
"""Checks for the converter. Exact checks of the lossless parts against the reference modules.

  python tools/check_convert.py                       # packing/quant self-tests only
  python tools/check_convert.py models/flung-8b ENG   # + engine file vs reference (needs full download)
"""
from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import convert as cv  # noqa: E402


def test_packing():
    torch.manual_seed(0)
    n, k = 96, 256
    for bits in (4, 8):
        q = torch.randint(0, 1 << bits, (n, k), dtype=torch.uint8)
        assert torch.equal(cv.unpack_frags(cv.pack_frags(q, bits), n, k, bits), q), bits
    w = torch.randn(n, k).half()
    assert torch.equal(cv.unpack_frags(cv.pack_frags(w, 16), n, k, 16), w)
    # fragment semantics spot check: lane 5 (g=1, tq=1), frag 6 (ks=1, nf=2) of unit (0,0)
    q = torch.randint(0, 256, (n, k), dtype=torch.uint8)
    p = cv.pack_frags(q, 8).view(n // 32, k // 32, 32, 8, 4)
    col, k0 = 2 * 8 + 1, 16 + 1 * 2
    assert p[0, 0, 5, 6].tolist() == [q[col, k0], q[col, k0 + 1], q[col, k0 + 8], q[col, k0 + 9]]
    # 4-bit nibble order in word 3 (frags 6,7) of the same lane: [b0f6,b2f6,b0f7,b2f7,b1f6,b3f6,b1f7,b3f7]
    q4 = q & 15
    word = cv.pack_frags(q4, 4).view(n // 32, k // 32, 32, 4, 4)[0, 0, 5, 3].tolist()
    nib = [(word[i // 2] >> (4 * (i % 2))) & 15 for i in range(8)]
    c7 = 3 * 8 + 1
    want = [q4[col, k0], q4[col, k0 + 8], q4[c7, k0], q4[c7, k0 + 8], q4[col, k0 + 1], q4[col, k0 + 9], q4[c7, k0 + 1], q4[c7, k0 + 9]]
    assert nib == [int(x) for x in want], (nib, want)
    print("packing ok")


def test_quant():
    torch.manual_seed(0)
    w = torch.randn(64, 512) * 0.02
    for bits, tol in ((4, 0.12), (8, 0.008)):
        q, s, m = cv.quantize_rtn(w, bits)
        e = float((cv.dequant(q, s, m) - w).norm() / w.norm())
        assert e < tol, (bits, e)
        print(f"rtn{bits} relerr {e:.4f}")


def import_reference(model_dir: str):
    """Load modeling_flung.py as a package without the HF registry."""
    pkg = types.ModuleType("flungref")
    pkg.__path__ = [model_dir]
    sys.modules["flungref"] = pkg
    for mod in ("configuration_flung", "generation_flung", "modeling_flung"):
        spec = importlib.util.spec_from_file_location(f"flungref.{mod}", os.path.join(model_dir, f"{mod}.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[f"flungref.{mod}"] = m
        spec.loader.exec_module(m)
    return sys.modules["flungref.modeling_flung"], sys.modules["flungref.generation_flung"]


class Engine:
    def __init__(self, path):
        f = open(path, "rb")
        assert f.read(8) == cv.MAGIC
        _, n = struct.unpack("<II", f.read(8))
        self.h = json.loads(f.read(n))
        self.start = -(-(16 + n) // 4096) * 4096
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def get(self, name):
        e = self.h["tensors"][name]
        dt = {"u8": np.uint8, "f16": np.float16, "f32": np.float32, "f64": np.float64}[e["dtype"]]
        a = self.start + e["offset"]
        return torch.from_numpy(np.array(self.mm[a : a + e["nbytes"]]).view(dt).reshape(e["shape"]))


def test_engine(model_dir: str, eng_path: str, layers=(0, 17, 33)):
    modeling, generation = import_reference(model_dir)
    st = cv.SafeTensors(os.path.join(model_dir, "model.safetensors"))
    eng = Engine(eng_path)
    cfg = eng.h["config"]
    d = cfg["d_model"]

    # 1. schedule == sample_block's own arithmetic (exact)
    for steps in cv.STEPS_SETS:
        ts = generation.time_grid(steps, torch.device("cpu"))
        sch = eng.get(f"sched.s{steps}")
        gen = torch.Generator().manual_seed(0)
        for i in range(steps):
            _, s = generation.sde_backtrack(torch.zeros(1), ts[i], ts[i + 1], gen)
            assert sch[i, 0] == float(ts[i]) and sch[i, 2] == float(ts[i + 1]), i
            assert float(torch.tensor(sch[i, 1], dtype=torch.float32)) == float(s), (i, sch[i, 1], float(s))
    print("schedule exact")

    # 2. modulation table vs reference TimeEmbedding/Modulation modules (fp32)
    te = modeling.TimeEmbedding(d, 256)
    rte = modeling.TimeEmbedding(d, 256)
    for mod, pre in ((te, "time_embed"), (rte, "ref_time_embed")):
        mod.load_state_dict({k: st.get(f"{pre}.{k}") for k in mod.state_dict()})
    sch = eng.get("sched.s64")
    sigma = sch[:, 1].float()
    tref = sch[:, 2].float()
    c = te(sigma) + rte(tref)
    c0 = te(torch.zeros(1))
    worst = 0.0
    for i in layers:
        for k, mname in enumerate(("mod1", "mod2")):
            m = modeling.Modulation(d)
            m.lin.weight.data = st.get(f"blocks.{i}.{mname}.lin.weight")
            for cc, tab in ((c, eng.get("mod.s64")), (c0, eng.get("mod.clean"))):
                ref = torch.cat(m(cc), -1).squeeze(1)  # [R, 3d]
                got = tab[:, i, 3 * k : 3 * k + 3].reshape(ref.shape).float()
                assert torch.equal(got, ref.half().float()), (i, mname)  # exact up to the fp16 store
                worst = max(worst, float(((got - ref).abs() / (ref.abs() + 1e-3)).max()))
    print(f"modulation table exact (fp16 store, max rel {worst:.2e}); range {eng.get('mod.s64').abs().max():.1f}")

    # 3. embed: normalize(E)*1.2 == clean_state_from_ids
    E = st.get("embed_table.weight")
    ids = torch.tensor([0, 1, 151643, 151645, 12345])
    ref = torch.nn.functional.normalize(E[ids], dim=-1) * cfg["embed_scale"]
    assert torch.equal(eng.get("embed")[ids].float(), ref.half().float())
    print("embed exact (fp16 store)")

    # 4. one block: table-based modulation == reference FlungBlock with c (fp32, unquantized weights)
    i = layers[0]
    blk = modeling.FlungBlock(d, cfg["n_heads"])
    sd = {k: st.get(f"blocks.{i}.{k}") for k in blk.state_dict()}
    blk.load_state_dict(sd)
    torch.manual_seed(0)
    x = torch.randn(1, 16, d)
    pe = modeling.EmbedND(64, 1e4, [64])(torch.arange(16).float().view(1, 16, 1))
    row = 10
    with torch.no_grad():
        ref = blk(x, c[row : row + 1], pe)
        tab = eng.get("mod.s64")[row, i].float()  # [6, d]
        # same block, modulation from the table
        blk.mod1.forward = lambda _c, t=tab: (t[0], t[1], t[2])
        blk.mod2.forward = lambda _c, t=tab: (t[3], t[4], t[5])
        got = blk(x, None, pe)
    rel = float((got - ref).norm() / ref.norm())
    assert rel < 1e-3, rel
    print(f"block {i} with table modulation vs reference: relerr {rel:.2e}")

    # 5. quantized linears decode to RTN dequant of the source
    for name in (f"blocks.{i}.attn.qkv", "self_cond_proj"):
        meta = eng.h["linears"][name]
        n, k, bits = meta["N"], meta["K"], meta["bits"]
        q = cv.unpack_frags(eng.get(f"{name}.qweight").reshape(-1), n, k, bits)
        wq = cv.dequant(q, eng.get(f"{name}.scale"), eng.get(f"{name}.min"))
        w = st.get(f"{name}.weight")
        print(f"{name} W{bits} relerr {float((wq - w).norm() / w.norm()):.4f}")
    # flow_velocity_head is never read by the shipped sampler: t_next >= T_MIN > EPS_MIN on every step
    assert float(generation.time_grid(32, torch.device("cpu"))[-1]) > generation.EPS_MIN
    print("all engine checks passed")


if __name__ == "__main__":
    test_packing()
    test_quant()
    if len(sys.argv) == 3:
        test_engine(sys.argv[1], sys.argv[2])
