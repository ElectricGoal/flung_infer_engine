#!/usr/bin/env python3
"""Round trip of tools/convert_zaya.py: read linears back from the engine file, undo the packing and the rotation, and
compare with the checkpoint. python tests/zaya_check_convert.py MODEL_DIR ENGINE_FILE [LAYER]

Checks per linear: the codes unpack to the converter's own quantization (relative error of the 4-bit grid, ~0.107 for
Gaussian rows; int8 RTN ~0.006), the GLU row pairing of gate_up, and the fp32 / int8 side tensors."""
import json
import math
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import orbit as O  # noqa: E402
from convert import dequant, unpack_frags  # noqa: E402
from convert_zaya import Shards  # noqa: E402


class Eng:
    def __init__(self, path):
        self.f = open(path, "rb")
        magic, ver, n = self.f.read(8), *struct.unpack("<II", self.f.read(8))
        assert magic == b"FLUNGENG" and ver == 1
        self.h = json.loads(self.f.read(n))
        self.base = -(-(16 + n) // 4096) * 4096

    def get(self, name):
        e = self.h["tensors"][name]
        self.f.seek(self.base + e["offset"])
        dt = {"u8": np.uint8, "f16": np.float16, "f32": np.float32, "i32": np.int32}[e["dtype"]]
        return torch.from_numpy(np.frombuffer(self.f.read(e["nbytes"]), dtype=dt).copy()).reshape(e["shape"])


def weight(eng, name):
    """The linear dequantized: Orbit rotated back, W ~ unrotate((u - 7.5) * sw); or int8 RTN, W ~ q * s + m per group."""
    m = eng.h["linears"][name]
    n, k = m["N"], m["K"]
    if "orbit" not in m:
        return dequant(unpack_frags(eng.get(f"{name}.qweight"), n, k, 8), eng.get(f"{name}.scale"), eng.get(f"{name}.min"))
    units = unpack_frags(eng.get(f"{name}.qweight"), n, k // 4, 16).view(torch.int16).to(torch.int32)
    u = torch.stack([(units >> (4 * i)) & 15 for i in range(4)], -1).reshape(n, k).float()
    wc = eng.get(f"{name}.wc")
    perm, sign = eng.get(m["orbit"]["perm"]).long(), eng.get(m["orbit"]["sign"])
    assert torch.equal(perm, O.rpbh(k)[0]) and torch.equal(sign, O.rpbh(k)[1])
    assert torch.allclose(wc[:, 1], 0.5 * u.sum(1) - 3.75 * k, atol=1e-2)  # the GEMM's offset term
    return O.unrotate((u - 7.5) * wc[:, :1], perm, sign)


def main():
    st, eng = Shards(sys.argv[1]), Eng(sys.argv[2])
    layer = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    p, src = f"layers.{layer}.", f"model.layers.{layer}."
    a = src + "self_attn.qkv_proj."
    ref = {"qkv": torch.cat([st.get(a + n + ".weight") for n in ("q_proj", "k_proj", "v_proj_current", "v_proj_delayed")]),
           "o": st.get(src + "self_attn.o_proj.weight"), "e3.down": st.get(src + "mlp.experts.down_proj")[3]}
    gu = st.get(src + "mlp.experts.gate_up_proj")[5]
    h = gu.shape[0] // 2  # converter pairs 16 gate rows with the 16 up rows of the same units
    ref["e5.gate_up"] = torch.stack([gu[:h].reshape(-1, 16, gu.shape[1]), gu[h:].reshape(-1, 16, gu.shape[1])], 1).reshape(gu.shape)
    for k, w in ref.items():
        deq = weight(eng, p + k)
        rel = float((deq - w).norm() / w.norm())
        orbit = "orbit" in eng.h["linears"][p + k]
        print(f"{p + k}: {'orbit' if orbit else 'int8 rtn'} relerr {rel:.4f}")
        assert (0.09 < rel < 0.125) if orbit else rel < 0.01, rel
    assert torch.equal(eng.get(p + "router.down"), st.get(src + "mlp.gate.down_proj.weight"))
    assert torch.equal(eng.get(p + "conv.g"), st.get(a + "conv_qk_grouped.weight"))
    e = st.get("model.embed_tokens.weight")[:4096]
    eq = eng.get("embed.q")[:4096].view(torch.int8).float() * eng.get("embed.s")[:4096, None]
    rel = float((eq - e).norm() / e.norm())
    print(f"embed int8 rows 0..4095: relerr {rel:.4f}")
    assert rel < 0.03, rel  # per-row absmax int8: rows with outliers lose more (0.023 measured on rows 0..4095)
    print("zaya convert round trip ok")


if __name__ == "__main__":
    main()
