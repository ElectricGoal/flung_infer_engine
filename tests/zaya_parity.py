#!/usr/bin/env python3
"""Engine logits against the Python reference, teacher-forced on one token sequence.

  build/zaya_engine out/zaya8b_orbit.eng --score eng.f32 < ids.txt          # [n][vocab] fp32
  python ref/zaya_ref.py logits --ids ids.txt --quant A --out ref_a.npy    # fake-quant reference, same n
  python tests/zaya_parity.py eng.f32 ref_a.npy [ref_bf16.npy]

Prints per pair: same top-1 token, mean KL(ref || other), max |logit difference|, and the top-1 margin where they differ.
"""
import sys

import numpy as np
import torch


def load(path, V=None):
    if path.endswith(".npy"):
        return torch.from_numpy(np.load(path)).float()
    a = np.fromfile(path, dtype=np.float32)
    return torch.from_numpy(a.reshape(-1, V)).float()


def compare(name, ref, other):
    lr, lo = ref.log_softmax(-1), other.log_softmax(-1)
    kl = (lr.exp() * (lr - lo)).sum(-1)
    same = ref.argmax(-1) == other.argmax(-1)
    top2 = ref.topk(2, -1).values
    margin = (top2[:, 0] - top2[:, 1])[~same]
    print(f"{name}: positions {len(ref)}, same top-1 {100 * same.float().mean():.1f}%, mean KL {kl.mean():.4f} "
          f"(max {kl.max():.4f}), max |dlogit| {(ref - other).abs().max():.3f}, "
          f"ref margin where top-1 differs: {[round(float(m), 3) for m in margin[:8]]}")
    return same.float().mean().item(), kl.mean().item()


def main():
    ref = load(sys.argv[2])
    eng = load(sys.argv[1], ref.shape[1])
    assert eng.shape == ref.shape, (eng.shape, ref.shape)
    compare("engine vs fake-quant reference", ref, eng)
    if len(sys.argv) > 3:
        bf = load(sys.argv[3])
        compare("engine vs bf16", bf, eng)
        compare("fake-quant reference vs bf16", bf, ref)


if __name__ == "__main__":
    main()
