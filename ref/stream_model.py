"""Exact bf16 FLUNG 8B reference that fits an 8 GB GPU by streaming one block at a time.

The math is the official `modeling_flung.py` / `generation_flung.py`, imported unchanged:
- the model object is the official `FlungModel`; only `model.blocks[i]` is swapped for a
  `StreamedBlock` that copies layer i's trunk weights into one shared official `FlungBlock`
  (the "worker") and calls its own `forward`;
- `mod1`/`mod2` (adaLN modulation, 2.6B params) are a pure function of `c` (= time embedding of
  the step's sigma and t_ref), identical for every token. They are computed with the official
  `Modulation` on the exact runtime input shape on first use and cached per (layer, c, L);
  later calls reuse the cached rows (asserted bit-identical across tokens), so mod weights are
  read once per grid step instead of every forward;
- embed table, output head and the small heads stay resident on the GPU.

Hooks for the golden dumps and the quant study: `weight_fn(layer, name, W) -> W` (fake-quant on
load), `kv_fn(layer, k, v) -> (k, v)` (fake-quant of the K/V a pass returns, which only the clean
passes keep), `act_fn` installed on worker linears via `set_act_hook`, `on_block(layer, h)`.
"""

from __future__ import annotations

import importlib
import os
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

DEFAULT_MODEL_DIR = Path(os.environ.get("FLUNG_MODEL_DIR", Path.home() / "Workspace/flung_infer_engine/models/flung-8b"))
TRUNK = ("attn.qkv.weight", "attn.proj.weight", "mlp.0.weight", "mlp.2.weight")
NORMS = ("attn.norm.query_norm.scale", "attn.norm.key_norm.scale")
LINEAR_OF = {"attn.qkv.weight": "attn.qkv", "attn.proj.weight": "attn.proj", "mlp.0.weight": "mlp.0", "mlp.2.weight": "mlp.2"}


def import_official(model_dir: Path = DEFAULT_MODEL_DIR):
    """Import the official modules as package `flung_official` (they use relative imports)."""
    if "flung_official" not in sys.modules:
        pkg = types.ModuleType("flung_official")
        pkg.__path__ = [str(model_dir)]
        sys.modules["flung_official"] = pkg
    mf = importlib.import_module("flung_official.modeling_flung")
    gf = importlib.import_module("flung_official.generation_flung")
    cf = importlib.import_module("flung_official.configuration_flung")
    return mf, gf, cf


class WeightStreamer:
    """Reads a block's trunk tensors from the mmapped safetensors into pinned buffers on a
    background thread (double-buffered) while the GPU runs the previous block."""

    def __init__(self, path: Path, depth: int):
        self.f = safe_open(str(path), framework="pt", device="cpu")
        self.depth = depth
        shapes = {n: self.f.get_slice(f"blocks.0.{n}").get_shape() for n in TRUNK + NORMS}
        self.slots = [{n: torch.empty(s, dtype=torch.bfloat16).pin_memory() for n, s in shapes.items()} for _ in range(2)]
        self.slot_free = [threading.Event(), threading.Event()]
        for e in self.slot_free:
            e.set()
        self.copy_done = [None, None]
        self.pool = ThreadPoolExecutor(1)
        self.pending: dict[int, object] = {}
        self.next_slot = 0
        self.first_streamed = 0  # where the prefetch wraps to after the last layer
        self.read_s = 0.0

    def _read(self, layer: int, slot: int):
        if self.copy_done[slot] is not None:
            self.copy_done[slot].synchronize()  # GPU finished reading this pinned slot
        t0 = time.perf_counter()
        for n, buf in self.slots[slot].items():
            buf.copy_(self.f.get_tensor(f"blocks.{layer}.{n}"))
        self.read_s += time.perf_counter() - t0
        return slot

    def prefetch(self, layer: int):
        if layer < self.depth and layer not in self.pending:
            self.pending[layer] = self.pool.submit(self._read, layer, self.next_slot)
            self.next_slot ^= 1

    def get(self, layer: int) -> int:
        self.prefetch(layer)
        slot = self.pending.pop(layer).result()
        self.prefetch(layer + 1 if layer + 1 < self.depth else self.first_streamed)
        return slot

    def mark_copied(self, slot: int):
        ev = torch.cuda.Event()
        ev.record()
        self.copy_done[slot] = ev

    def get_mod(self, layer: int, which: str) -> torch.Tensor:
        return self.f.get_tensor(f"blocks.{layer}.{which}.lin.weight")


class CachedModulation(nn.Module):
    """Stands in for the worker's `mod1`/`mod2`: returns the official Modulation output from a cache."""

    def __init__(self, owner: "StreamState", which: str):
        super().__init__()
        self.owner, self.which = owner, which

    def forward(self, c: torch.Tensor):
        return self.owner.modulation(self.which, c)


class StreamState:
    def __init__(self, model, mf, path: Path, device, resident_blocks: int = 0):
        cfg = model.config
        self.mf, self.device, self.depth = mf, device, cfg.depth
        self.streamer = WeightStreamer(path, cfg.depth)
        with torch.device("meta"):
            worker = mf.FlungBlock(cfg.d_model, cfg.n_heads, mlp_ratio=cfg.mlp_ratio, swiglu_mult=cfg.swiglu_mult,
                                   mlp_type=cfg.mlp_type, linear_bias=cfg.linear_bias, trunk_init="none")
            self.mod_worker = mf.Modulation(cfg.d_model, disable_bias=True)
        self.worker = worker.to_empty(device=device).to(torch.bfloat16)
        self.mod_worker = self.mod_worker.to_empty(device=device).to(torch.bfloat16)
        self.worker.mod1 = CachedModulation(self, "mod1")
        self.worker.mod2 = CachedModulation(self, "mod2")
        self.params = {n: self.worker.get_parameter(n) for n in TRUNK + NORMS}
        self.resident: dict[int, dict[str, torch.Tensor]] = {}
        for i in range(resident_blocks):
            slot = self.streamer.get(i)
            self.resident[i] = {n: t.to(device) for n, t in self.streamer.slots[slot].items()}
            self.streamer.mark_copied(slot)
        self.streamer.pending.clear()
        self.streamer.first_streamed = resident_blocks
        self.mod_cache: dict[tuple, torch.Tensor] = {}
        self.mod_misses = 0
        self.layer = 0
        self._c_obj, self._c_key = None, None
        self.weight_fn = None  # (layer, name, W_bf16_gpu) -> W
        self.kv_fn = None  # (layer, k, v) -> (k, v)
        self.on_block = None  # (layer, h_out) -> None
        self.load_s = 0.0

    # -- modulation cache ------------------------------------------------------------------
    def modulation(self, which: str, c: torch.Tensor):
        if c is not self._c_obj:
            self._c_obj = c
            self._c_key = (tuple(c.shape), c.dtype, c[0, 0].float().cpu().numpy().tobytes())
        key = (self.layer, which, self._c_key)
        row = self.mod_cache.get(key)
        if row is None:
            self.mod_misses += 1
            self.mod_worker.lin.weight.data.copy_(self.streamer.get_mod(self.layer, which))
            out = torch.cat(self.mod_worker(c), dim=-1)  # official Modulation.forward on the runtime shape
            row = out[:, :1].clone()  # clone: a view would pin the whole [B, L, 3D] output
            if not torch.equal(out, row.expand_as(out)):
                raise AssertionError("modulation rows differ across tokens; cannot cache per row")
            self.mod_cache[key] = row
        return row.expand(c.shape[0], c.shape[1], row.shape[-1]).chunk(3, dim=-1)

    # -- trunk weights ---------------------------------------------------------------------
    def load(self, layer: int):
        t0 = time.perf_counter()
        self.layer = layer
        if layer in self.resident:
            src, slot = self.resident[layer], None
        else:
            slot = self.streamer.get(layer)
            src = self.streamer.slots[slot]
        for n, p in self.params.items():
            p.data.copy_(src[n], non_blocking=True)
        if slot is not None:
            self.streamer.mark_copied(slot)
        if layer + 1 < self.depth and (layer + 1) in self.resident:
            self.streamer.prefetch(len(self.resident))
        if self.weight_fn is not None:
            for n in TRUNK:
                self.params[n].data.copy_(self.weight_fn(layer, n, self.params[n].data))
        self.load_s += time.perf_counter() - t0


class StreamedBlock(nn.Module):
    """Drop-in for `FlungBlock` at index `layer`: loads the layer into the worker, runs it."""

    def __init__(self, state: StreamState, layer: int):
        super().__init__()
        self.state, self.layer = [state], layer  # list: keep state out of the module tree

    def forward(self, x, c, pe, attn_mask=None, past_kv=None, return_kv=False):
        st = self.state[0]
        st.load(self.layer)
        out = st.worker(x, c, pe, attn_mask=attn_mask, past_kv=past_kv, return_kv=return_kv)
        if return_kv and st.kv_fn is not None:
            h, (k, v) = out
            out = (h, st.kv_fn(self.layer, k, v))
        if st.on_block is not None:
            st.on_block(self.layer, out[0] if return_kv else out)
        return out


def load_streamed(model_dir: Path = DEFAULT_MODEL_DIR, device: str = "cuda", resident_blocks: int = 0):
    """Official FlungModel with streamed blocks. Returns (model, state, official modules)."""
    model_dir = Path(model_dir)
    mf, gf, cf = import_official(model_dir)
    config = cf.FlungConfig.from_pretrained(str(model_dir))
    with torch.device("meta"):
        model = mf.FlungModel(config)
    path = model_dir / "model.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = [k for k in f.keys() if not k.startswith("blocks.")]
        # embed table first and alone: building normalize(E) peaks at ~4.4 GB before anything else is loaded
        model.load_state_dict({"embed_table.weight": f.get_tensor("embed_table.weight")}, strict=False, assign=True)
        _embed_table_to_cpu(model)
        sd = {k: f.get_tensor(k).to(device) for k in keys if k != "embed_table.weight"}
    state = StreamState(model, mf, path, device, resident_blocks)
    model.blocks = nn.ModuleList([StreamedBlock(state, i) for i in range(config.depth)])
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected and all(k.startswith("blocks.") or k == "embed_table.weight" for k in missing), (missing, unexpected)
    model.eval()
    model._official_mf = mf
    from_dir = model.flung_generation_config.update_from_pretrained(str(model_dir))
    model.flung_generation_config = from_dir
    return model, state, (mf, gf, cf)


def _embed_table_to_cpu(model):
    """Frees ~3.3 GB of VRAM, exactly.
    - Raw embed table -> CPU: `clean_state_from_ids` is gather + normalize, so gathering the rows on
      CPU and normalizing on the GPU is bit-identical.
    - The official clean estimate keeps normalize(E) as an fp32 cache (2.2 GB) and autocast makes a
      bf16 copy of it for the matmul on every call (1.1 GB transient). We build the fp32 cache with
      the official call, keep only its bf16 cast N16, and run `probs.bf16() @ N16`: the same GEMM on
      the same bf16 operands that autocast runs.
    ref/test_stream.py checks the whole sampler bit-for-bit against the unmodified model."""
    import torch.nn.functional as F

    w_cpu = model.embed_table.weight.data
    model.embed_table.weight = nn.Parameter(w_cpu.to("cuda"), requires_grad=False)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        n16 = model._normalized_embed_weight(torch.float32).to(torch.bfloat16)
    model.__dict__.pop("_normalized_embed_cache")
    # GPU placeholder: `generate` takes its device from the first parameter (this one).
    model.embed_table.weight = nn.Parameter(model.embed_table.weight.data[:1].clone(), requires_grad=False)
    torch.cuda.empty_cache()
    scale = model.embed_scale

    def clean_state_from_ids(token_ids):
        rows = F.embedding(token_ids.cpu(), w_cpu).to(token_ids.device)
        x = F.normalize(rows, dim=-1)
        return x if scale == 1.0 else x * scale

    def expected_state_from_logits(logits, temperature: float = 1.0):
        probs = F.softmax(logits / temperature, dim=-1)
        x = probs.to(torch.bfloat16) @ n16
        return x if scale == 1.0 else x * scale

    model.clean_state_from_ids = clean_state_from_ids
    model.expected_state_from_logits = expected_state_from_logits
    model.normalized_embed_bf16 = n16


def load_tokenizer(model_dir: Path = DEFAULT_MODEL_DIR):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Smoke test: one chat reply from the streamed bf16 reference")
    ap.add_argument("--prompt", default="What is the capital of France? Answer in one sentence.")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--resident", type=int, default=0)
    a = ap.parse_args()
    model, st, _ = load_streamed(resident_blocks=a.resident)
    tok = load_tokenizer()
    n_fwd = [0]
    orig_forward = model.forward

    def counted(*args, **kw):
        n_fwd[0] += 1
        return orig_forward(*args, **kw)

    model.forward = counted
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate_chat([{"role": "user", "content": a.prompt}], tok, steps=a.steps, max_new_tokens=a.max_new_tokens)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(repr(out["text"]))
    print(f"nfe/block={out['nfe_per_block']:.2f} forwards={n_fwd[0]} total={dt:.1f}s s/forward={dt / n_fwd[0]:.2f} "
          f"disk_read={st.streamer.read_s:.1f}s mod_misses={st.mod_misses} "
          f"peak_vram={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB")
