"""Quantization configurations as `Hooks` (shared by the replay study and the streamed e2e runs).

Calibration artifacts live in `<quant_dir>`:
  calib_stats.safetensors   L{i}.{name}.xmax  per-input-channel absmax of the linear's input
  awq.safetensors           L{i}.{name}.s     AWQ per-input-channel scale (weight*s, act/s)
  gptq/L{i}.safetensors     {name}.q (uint8, one nibble per byte), {name}.scale, {name}.zero
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

import quant as Q
from replay import Hooks

LIN = ("attn.qkv.weight", "attn.proj.weight", "mlp.0.weight", "mlp.2.weight")


class Artifacts:
    def __init__(self, quant_dir: Path, device="cuda"):
        self.dir, self.dev = Path(quant_dir), device
        self._awq = self._stats = None

    @property
    def awq(self):
        if self._awq is None:
            self._awq = load_file(str(self.dir / "awq.safetensors"), device=self.dev)
        return self._awq

    @property
    def stats(self):
        if self._stats is None:
            self._stats = load_file(str(self.dir / "calib_stats.safetensors"), device=self.dev)
        return self._stats

    def gptq_weight(self, layer: int, name: str) -> torch.Tensor:
        with safe_open(str(self.dir / "gptq" / f"L{layer:02d}.safetensors"), framework="pt", device=self.dev) as f:
            return Q.int4_dequant(f.get_tensor(f"{name}.q"), f.get_tensor(f"{name}.scale").float(),
                                  f.get_tensor(f"{name}.zero").float())


def smooth_scale(art: Artifacts, layer: int, name: str, w: torch.Tensor, alpha: float = 0.5):
    """SmoothQuant s_j = max|X_j|^a / max|W_j|^(1-a); act is divided by s, weight multiplied."""
    xmax = art.stats[f"L{layer}.{name}.xmax"].float().clamp(min=1e-5)
    wmax = w.float().abs().amax(0).clamp(min=1e-5)
    return (xmax.pow(alpha) / wmax.pow(1 - alpha)).clamp(min=1e-5)


def make_hooks(spec: dict, art: Artifacts | None = None) -> Hooks:
    """spec keys:
    w: None | 'rtn' | 'awq' | 'gptq'        trunk weight quant (int4 g128)
    a8: None | 'all' | 'no_down' | 'smooth_down'   per-token int8 activations on trunk linears
    layers: optional set of layers the weight quant applies to; linears: optional set of names
    head: None | 'w8' | 'w4';  kv: None | 'fp8'
    """
    w_mode, a8 = spec.get("w"), spec.get("a8")
    w8 = {(int(l), n) for l, n in spec.get("w8", [])}  # (layer, name) pairs kept at W8 (converter RTN g128)
    w8_layers, w8_names = set(spec.get("w8_layers", [])), set(spec.get("w8_names", []))
    layers, linears = spec.get("layers"), spec.get("linears")
    smooth_cache: dict = {}

    def pre_scale(layer, name, w=None):
        if w_mode == "awq":
            return art.awq[f"L{layer}.{name}.s"].float()
        if a8 == "smooth_down" and name == "mlp.2.weight":
            key = (layer, name)
            if key not in smooth_cache:
                smooth_cache[key] = smooth_scale(art, layer, name, w)
            return smooth_cache[key]
        return None

    def applies(layer, name):
        return (layers is None or layer in layers) and (linears is None or name in linears)

    def weight(layer, name, w):
        if (layer, name) in w8 or layer in w8_layers or name in w8_names:
            return Q.rtn_minmax(w, 8).to(w.dtype)
        s = pre_scale(layer, name, w)
        if not applies(layer, name) or w_mode is None:
            return w if s is None else w  # smoothing alone is exact for an unquantized weight
        if w_mode == "gptq":
            return art.gptq_weight(layer, name).to(w.dtype)
        if s is None:
            return Q.rtn(w).to(w.dtype)
        return (Q.rtn(w.float() * s) / s).to(w.dtype)

    def act(layer, name, x):
        if a8 is None or (a8 == "no_down" and name == "mlp.2.weight"):
            return x
        s = pre_scale(layer, name, None) if (w_mode == "awq" or name == "mlp.2.weight") else None
        if s is None:
            return Q.act_int8(x)
        return (Q.act_int8(x.float() / s) * s).to(x.dtype)

    head_fn = {"w8": Q.int8_per_channel, "w4": Q.rtn}.get(spec.get("head"))
    # row-wise quantizers: chunk the 152k-row head so the fp32 temporaries stay small
    head = None if head_fn is None else (
        lambda w: torch.cat([head_fn(w[i:i + 8192]).to(w.dtype) for i in range(0, w.shape[0], 8192)]))
    kv = (lambda layer, k, v: (Q.fp8_per_head(k), Q.fp8_per_head(v))) if spec.get("kv") == "fp8" else None
    return Hooks(weight=weight if (w_mode or a8 == "smooth_down") else None, act=act if a8 else None,
                 kv=kv, head=head)
