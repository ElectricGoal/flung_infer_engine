"""Fake-quant primitives for the sensitivity study (all on GPU, fp32 math, bf16 results).

Weights: int4 asymmetric (uint4 + per-group fp16 scale and zero), group 128 along the input dim.
  RTN, AWQ (activation-aware per-input-channel scale search) and GPTQ (OBS column updates).
Activations: int8 symmetric per token (row) absmax. KV: fp8 e4m3 with one scale per head.
"""

from __future__ import annotations

import torch

GROUP = 128


# -- int4 weights -------------------------------------------------------------------------------
def int4_params(w: torch.Tensor, group: int = GROUP):
    """Per-group asym params for w [out, in] (fp32). Returns scale, zero [out, in//group]."""
    g = w.reshape(w.shape[0], -1, group)
    lo, hi = g.amin(-1).clamp(max=0), g.amax(-1).clamp(min=0)
    scale = ((hi - lo) / 15).clamp(min=1e-8)
    zero = (-lo / scale).round().clamp(0, 15)
    return scale.half().float(), zero  # scale stored as fp16


def int4_quant(w: torch.Tensor, scale, zero, group: int = GROUP):
    g = w.reshape(w.shape[0], -1, group)
    q = (g / scale[..., None] + zero[..., None]).round().clamp(0, 15)
    return q.reshape(w.shape).to(torch.uint8)


def int4_dequant(q: torch.Tensor, scale, zero, group: int = GROUP):
    g = q.float().reshape(q.shape[0], -1, group)
    return ((g - zero[..., None]) * scale[..., None]).reshape(q.shape)


def rtn(w: torch.Tensor, group: int = GROUP) -> torch.Tensor:
    w = w.float()
    s, z = int4_params(w, group)
    return int4_dequant(int4_quant(w, s, z, group), s, z, group)


def rtn_minmax(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    """the converter scheme (tools/convert.py quantize_rtn): asym g128, w ~ q*s + m with
    s = (hi-lo)/qmax, m = lo, both fp16, no integer zero. Used for the W8 matrices of a mixed recipe."""
    n, k = w.shape
    g = w.float().view(n, k // group, group)
    lo, hi = g.amin(-1), g.amax(-1)
    qmax = (1 << bits) - 1
    s = ((hi - lo) / qmax).clamp(min=1e-8).half().float()
    m = lo.half().float()
    q = torch.round((g - m[..., None]) / s[..., None]).clamp(0, qmax)
    return (q * s[..., None] + m[..., None]).view(n, k)


def int8_per_channel(w: torch.Tensor) -> torch.Tensor:
    """W8 symmetric per output row (used for the output head)."""
    w = w.float()
    s = (w.abs().amax(1, keepdim=True) / 127).clamp(min=1e-8).half().float()
    return (w / s).round().clamp(-127, 127) * s


# -- AWQ ----------------------------------------------------------------------------------------
@torch.no_grad()
def awq_search(w: torch.Tensor, x: torch.Tensor, grid: int = 20, group: int = GROUP):
    """w [out,in] bf16, x [N,in] calibration inputs. Returns (best per-input-channel scale s, loss table).
    Effective weight is rtn(w * s) / s; at runtime the activation is divided by s (folded upstream)."""
    w, x = w.float(), x.float()
    ref = x @ w.T
    xmean = x.abs().mean(0)
    best, best_s, losses = float("inf"), None, []
    for i in range(grid):
        alpha = i / grid
        s = xmean.pow(alpha).clamp(min=1e-4)
        s = s / (s.max() * s.min()).sqrt()
        out = x @ (rtn(w * s, group) / s).T
        loss = (out - ref).pow(2).mean().item()
        losses.append(loss)
        if loss < best:
            best, best_s = loss, s.clone()
    return best_s, losses


# -- GPTQ ---------------------------------------------------------------------------------------
@torch.no_grad()
def gptq(w: torch.Tensor, H: torch.Tensor, group: int = GROUP, damp: float = 0.01, block: int = 128):
    """Standard GPTQ (no act-order, static groups) for w [out,in] with Hessian H = X^T X [in,in].
    Returns (q uint8 [out,in], scale [out,in//group], zero [out,in//group]); groups are fixed
    left-to-right so the result is a plain g128 asym int4 tensor."""
    W = w.float().clone()
    H = H.float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    if not torch.isfinite(H).all():
        raise ValueError(f"non-finite Hessian: {(~torch.isfinite(H)).sum().item()} entries")
    H64 = H.double()
    eye = torch.eye(H.shape[0], device=H.device, dtype=torch.float64)
    for d in (damp, damp * 10, damp * 100):  # escalate damping if H is numerically indefinite
        try:
            Lc = torch.linalg.cholesky(H64 + d * torch.mean(torch.diag(H64)) * eye)
            Lc = torch.cholesky_inverse(Lc)
            Hinv = torch.linalg.cholesky(Lc, upper=True).float()
            del Lc
            break
        except torch.linalg.LinAlgError:
            if d == damp * 100:
                dg = torch.diag(H64)
                raise ValueError(f"H not PD: diag min {dg.min().item():.3g} max {dg.max().item():.3g} "
                                 f"mean {dg.mean().item():.3g}")
    ncols = W.shape[1]
    Q = torch.zeros_like(W, dtype=torch.uint8)
    scales = torch.zeros(W.shape[0], ncols // group, device=W.device)
    zeros = torch.zeros_like(scales)
    del H64, eye, H
    for i1 in range(0, ncols, block):
        i2 = min(i1 + block, ncols)
        W1, Err1, Hinv1 = W[:, i1:i2].clone(), torch.zeros_like(W[:, i1:i2]), Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                s, z = int4_params(torch.cat([W1[:, i:], W[:, i2:]], 1)[:, :group], group)
                scales[:, col // group], zeros[:, col // group] = s[:, 0], z[:, 0]
            s, z = scales[:, col // group], zeros[:, col // group]
            q = (W1[:, i] / s + z).round().clamp(0, 15)
            Q[:, col] = q.to(torch.uint8)
            dq = (q - z) * s
            err = (W1[:, i] - dq) / Hinv1[i, i]
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None, :]
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, scales, zeros


# -- activations / KV -----------------------------------------------------------------------------
def act_int8(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric int8 fake-quant over the last dim."""
    xf = x.float()
    s = (xf.abs().amax(-1, keepdim=True) / 127).clamp(min=1e-8)
    return ((xf / s).round().clamp(-127, 127) * s).to(x.dtype)


FP8_MAX = 448.0


def fp8_per_head(t: torch.Tensor) -> torch.Tensor:
    """t [B, H, N, d]: e4m3 fake-quant with one scale per head (amax over this write)."""
    tf = t.float()
    s = (tf.abs().amax(dim=(0, 2, 3), keepdim=True) / FP8_MAX).clamp(min=1e-8)
    return ((tf / s).to(torch.float8_e4m3fn).float() * s).to(t.dtype)


def self_test():
    torch.manual_seed(0)
    w = torch.randn(256, 512)
    q = rtn(w)
    assert (q - w).abs().max() < (w.abs().max() * 2 / 15), "rtn error too large"
    x = torch.randn(1024, 512)
    H = x.T @ x
    Q, s, z = gptq(w, H)
    e_g = ((x @ int4_dequant(Q, s, z).T - x @ w.T) ** 2).mean()
    e_r = ((x @ q.T - x @ w.T) ** 2).mean()
    assert e_g < e_r, f"gptq {e_g} should beat rtn {e_r}"
    s_awq, _ = awq_search(w, x)
    assert torch.isfinite(s_awq).all()
    assert (act_int8(x) - x).abs().max() < x.abs().max() / 127
    kv = torch.randn(1, 4, 16, 8)
    assert (fp8_per_head(kv) - kv).abs().max() < 0.1 * kv.abs().max()
    print(f"quant self-test ok: gptq mse {e_g:.4f} < rtn mse {e_r:.4f}")


if __name__ == "__main__":
    self_test()
