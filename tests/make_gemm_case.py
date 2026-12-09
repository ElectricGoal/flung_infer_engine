#!/usr/bin/env python3
"""Write a GEMM test case: header (N, K, bits), A fp16 [128,K], packed W, scale, min, expected C fp32."""
import struct, sys, os
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import convert as cv

def main(out, n, k, bits):
    torch.manual_seed(bits)
    w = torch.randn(n, k) * 0.02
    a = torch.randn(128, k).half()
    if bits == 16:
        wq = w.half()
        packed, s, m, wd = cv.pack_frags(wq, 16), torch.zeros(0).half(), torch.zeros(0).half(), wq.float()
    else:
        q, s, m = cv.quantize_rtn(w, bits)
        packed, wd = cv.pack_frags(q, bits), cv.dequant(q, s, m)
        # kernel dequant computes q*s+m in fp16: match its rounding
        wd = (q.view(n, k // 128, 128).half() * s.t()[..., None] + m.t()[..., None]).float().view(n, k)
    c = a.double() @ wd.double().t()
    with open(out, "wb") as f:
        f.write(struct.pack("<iii", n, k, bits))
        for t in (a, packed, s, m, c.float()):
            f.write(t.contiguous().view(torch.uint8).numpy().tobytes())

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
